import os
import shutil
import gzip
import json
import sqlite3
import tarfile
import schedule
import time
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
import boto3
from cryptography.fernet import Fernet
import threading
import subprocess


@dataclass
class BackupConfig:
    """Configuration for backup operations"""
    backup_directory: str = "backups"
    retention_days: int = 30
    compression_enabled: bool = True
    encryption_enabled: bool = True
    cloud_backup_enabled: bool = False
    cloud_provider: str = "aws"  # aws, gcp, azure
    bucket_name: str = ""
    aws_access_key: str = ""
    aws_secret_key: str = ""
    aws_region: str = "us-east-1"
    schedule_daily: str = "02:00"  # 2 AM daily
    schedule_weekly: str = "SUNDAY"
    schedule_monthly: str = "1"  # 1st day of month


@dataclass
class BackupMetadata:
    """Metadata for backup files"""
    backup_id: str
    timestamp: datetime
    backup_type: str  # full, incremental, differential
    size_bytes: int
    files_count: int
    checksum: str
    encrypted: bool
    compressed: bool
    database_version: str
    application_version: str
    description: str = ""


class EncryptionManager:
    """Handle backup encryption/decryption"""

    def __init__(self, key_file: str = "backup_key.key"):
        self.key_file = key_file
        self.logger = logging.getLogger(__name__)
        self._ensure_key_exists()

    def _ensure_key_exists(self):
        """Ensure encryption key exists"""
        if not os.path.exists(self.key_file):
            key = Fernet.generate_key()
            with open(self.key_file, 'wb') as f:
                f.write(key)
            os.chmod(self.key_file, 0o600)  # Restrict permissions
            self.logger.info("New encryption key generated")

    def get_cipher(self) -> Fernet:
        """Get Fernet cipher instance"""
        with open(self.key_file, 'rb') as f:
            key = f.read()
        return Fernet(key)

    def encrypt_file(self, file_path: str, output_path: str):
        """Encrypt a file"""
        cipher = self.get_cipher()

        with open(file_path, 'rb') as infile:
            data = infile.read()

        encrypted_data = cipher.encrypt(data)

        with open(output_path, 'wb') as outfile:
            outfile.write(encrypted_data)

    def decrypt_file(self, encrypted_path: str, output_path: str):
        """Decrypt a file"""
        cipher = self.get_cipher()

        with open(encrypted_path, 'rb') as infile:
            encrypted_data = infile.read()

        decrypted_data = cipher.decrypt(encrypted_data)

        with open(output_path, 'wb') as outfile:
            outfile.write(decrypted_data)


class CloudStorageManager:
    """Manage cloud storage operations"""

    def __init__(self, config: BackupConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.client = None

        if config.cloud_backup_enabled:
            self._initialize_client()

    def _initialize_client(self):
        """Initialize cloud storage client"""
        try:
            if self.config.cloud_provider == "aws":
                self.client = boto3.client(
                    's3',
                    aws_access_key_id=self.config.aws_access_key,
                    aws_secret_access_key=self.config.aws_secret_key,
                    region_name=self.config.aws_region
                )
                self.logger.info("AWS S3 client initialized")
            else:
                self.logger.warning(f"Unsupported cloud provider: {self.config.cloud_provider}")
        except Exception as e:
            self.logger.error(f"Failed to initialize cloud client: {e}")
            self.client = None

    def upload_backup(self, local_path: str, remote_key: str) -> bool:
        """Upload backup to cloud storage"""
        if not self.client:
            return False

        try:
            if self.config.cloud_provider == "aws":
                self.client.upload_file(
                    local_path,
                    self.config.bucket_name,
                    remote_key
                )
                self.logger.info(f"Backup uploaded to S3: {remote_key}")
                return True
        except Exception as e:
            self.logger.error(f"Failed to upload backup: {e}")
            return False

    def download_backup(self, remote_key: str, local_path: str) -> bool:
        """Download backup from cloud storage"""
        if not self.client:
            return False

        try:
            if self.config.cloud_provider == "aws":
                self.client.download_file(
                    self.config.bucket_name,
                    remote_key,
                    local_path
                )
                self.logger.info(f"Backup downloaded from S3: {remote_key}")
                return True
        except Exception as e:
            self.logger.error(f"Failed to download backup: {e}")
            return False

    def list_backups(self) -> List[str]:
        """List available backups in cloud storage"""
        if not self.client:
            return []

        try:
            if self.config.cloud_provider == "aws":
                response = self.client.list_objects_v2(
                    Bucket=self.config.bucket_name,
                    Prefix="backups/"
                )
                return [obj['Key'] for obj in response.get('Contents', [])]
        except Exception as e:
            self.logger.error(f"Failed to list backups: {e}")
            return []


class DatabaseBackupManager:
    """Handle database backup operations"""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self.logger = logging.getLogger(__name__)

    def create_backup(self, backup_path: str) -> bool:
        """Create database backup"""
        try:
            # For SQLite, we can use the backup API
            source_conn = sqlite3.connect(self.db_path)
            backup_conn = sqlite3.connect(backup_path)

            # Perform backup
            source_conn.backup(backup_conn)

            source_conn.close()
            backup_conn.close()

            self.logger.info(f"Database backup created: {backup_path}")
            return True

        except Exception as e:
            self.logger.error(f"Database backup failed: {e}")
            return False

    def restore_backup(self, backup_path: str) -> bool:
        """Restore database from backup"""
        try:
            # Stop application before restore (would need coordination)

            # Create backup of current database
            current_backup = f"{self.db_path}.pre_restore_{int(time.time())}"
            shutil.copy2(self.db_path, current_backup)

            # Restore from backup
            shutil.copy2(backup_path, self.db_path)

            self.logger.info(f"Database restored from: {backup_path}")
            return True

        except Exception as e:
            self.logger.error(f"Database restore failed: {e}")
            return False


class FileSystemBackupManager:
    """Handle file system backup operations"""

    def __init__(self, config: BackupConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)

    def create_full_backup(self, source_dirs: List[str], backup_name: str) -> str:
        """Create full backup of specified directories"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_filename = f"{backup_name}_full_{timestamp}.tar.gz"
        backup_path = os.path.join(self.config.backup_directory, backup_filename)

        os.makedirs(self.config.backup_directory, exist_ok=True)

        try:
            with tarfile.open(backup_path, 'w:gz') as tar:
                for source_dir in source_dirs:
                    if os.path.exists(source_dir):
                        tar.add(source_dir, arcname=os.path.basename(source_dir))

            self.logger.info(f"Full backup created: {backup_path}")
            return backup_path

        except Exception as e:
            self.logger.error(f"Full backup failed: {e}")
            return ""

    def create_incremental_backup(self, source_dirs: List[str],
                                  backup_name: str, since_date: datetime) -> str:
        """Create incremental backup of files modified since date"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_filename = f"{backup_name}_incremental_{timestamp}.tar.gz"
        backup_path = os.path.join(self.config.backup_directory, backup_filename)

        os.makedirs(self.config.backup_directory, exist_ok=True)

        try:
            with tarfile.open(backup_path, 'w:gz') as tar:
                for source_dir in source_dirs:
                    if os.path.exists(source_dir):
                        self._add_modified_files(tar, source_dir, since_date)

            self.logger.info(f"Incremental backup created: {backup_path}")
            return backup_path

        except Exception as e:
            self.logger.error(f"Incremental backup failed: {e}")
            return ""

    def _add_modified_files(self, tar: tarfile.TarFile, directory: str, since_date: datetime):
        """Add files modified since specified date to tar archive"""
        for root, dirs, files in os.walk(directory):
            for file in files:
                file_path = os.path.join(root, file)
                file_mtime = datetime.fromtimestamp(os.path.getmtime(file_path))

                if file_mtime > since_date:
                    # Calculate archive name relative to source directory
                    arcname = os.path.relpath(file_path, os.path.dirname(directory))
                    tar.add(file_path, arcname=arcname)

    def extract_backup(self, backup_path: str, extract_dir: str) -> bool:
        """Extract backup archive"""
        try:
            os.makedirs(extract_dir, exist_ok=True)

            with tarfile.open(backup_path, 'r:gz') as tar:
                tar.extractall(extract_dir)

            self.logger.info(f"Backup extracted to: {extract_dir}")
            return True

        except Exception as e:
            self.logger.error(f"Backup extraction failed: {e}")
            return False


class BackupManager:
    """Main backup management system"""

    def __init__(self, config: BackupConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)

        # Initialize components
        self.encryption_manager = EncryptionManager()
        self.cloud_manager = CloudStorageManager(config)
        self.db_manager = DatabaseBackupManager("data/news_analysis.db")
        self.fs_manager = FileSystemBackupManager(config)

        # Ensure backup directory exists
        os.makedirs(config.backup_directory, exist_ok=True)

        # Setup scheduled backups
        self._setup_scheduled_backups()

    def _setup_scheduled_backups(self):
        """Setup automated backup schedules"""
        # Daily backup
        schedule.every().day.at(self.config.schedule_daily).do(
            self._run_scheduled_backup, "daily"
        )

        # Weekly backup - map day names to schedule methods
        weekly_day_map = {
            'MONDAY': schedule.every().monday,
            'TUESDAY': schedule.every().tuesday,
            'WEDNESDAY': schedule.every().wednesday,
            'THURSDAY': schedule.every().thursday,
            'FRIDAY': schedule.every().friday,
            'SATURDAY': schedule.every().saturday,
            'SUNDAY': schedule.every().sunday
        }

        weekly_day = self.config.schedule_weekly.upper()
        if weekly_day in weekly_day_map:
            weekly_day_map[weekly_day].at(self.config.schedule_daily).do(
                self._run_scheduled_backup, "weekly"
            )
        else:
            # Fallback to every week if day is invalid
            schedule.every().week.at(self.config.schedule_daily).do(
                self._run_scheduled_backup, "weekly"
            )

        # Monthly backup - since schedule library doesn't support monthly directly,
        # we'll check for first day of month daily
        schedule.every().day.at(self.config.schedule_daily).do(
            self._check_monthly_backup
        )

        self.logger.info("Backup schedules configured")

    def _check_monthly_backup(self):
        """Check if monthly backup should run today"""
        from datetime import datetime

        today = datetime.now()
        target_day = int(self.config.schedule_monthly)

        # Run monthly backup on the configured day of the month
        if today.day == target_day:
            self._run_scheduled_backup("monthly")

    def _run_scheduled_backup(self, backup_type: str):
        """Run scheduled backup"""
        try:
            self.logger.info(f"Starting scheduled {backup_type} backup")

            if backup_type == "daily":
                self.create_incremental_backup()
            elif backup_type == "weekly":
                self.create_full_backup()
            elif backup_type == "monthly":
                self.create_full_backup()
                self.cleanup_old_backups()

        except Exception as e:
            self.logger.error(f"Scheduled {backup_type} backup failed: {e}")

    def create_full_backup(self, description: str = "") -> Optional[BackupMetadata]:
        """Create complete system backup"""
        self.logger.info("Starting full backup")

        backup_id = f"full_{int(time.time())}"

        try:
            # Create temporary directory for backup assembly
            temp_dir = os.path.join(self.config.backup_directory, f"temp_{backup_id}")
            os.makedirs(temp_dir, exist_ok=True)

            # Backup database
            db_backup_path = os.path.join(temp_dir, "database.db")
            if not self.db_manager.create_backup(db_backup_path):
                raise Exception("Database backup failed")

            # Backup application files
            source_dirs = ["data", "cache", "logs", "config"]
            existing_dirs = [d for d in source_dirs if os.path.exists(d)]

            fs_backup_path = self.fs_manager.create_full_backup(
                existing_dirs, backup_id
            )

            if not fs_backup_path:
                raise Exception("File system backup failed")

            # Process backup (compression, encryption)
            final_backup_path = self._process_backup(fs_backup_path, backup_id)

            # Create metadata
            metadata = self._create_backup_metadata(
                backup_id, "full", final_backup_path, description
            )

            # Save metadata
            self._save_backup_metadata(metadata)

            # Upload to cloud if enabled
            if self.config.cloud_backup_enabled:
                cloud_key = f"backups/{backup_id}.backup"
                self.cloud_manager.upload_backup(final_backup_path, cloud_key)

            # Cleanup temporary files
            shutil.rmtree(temp_dir, ignore_errors=True)
            if fs_backup_path != final_backup_path:
                os.remove(fs_backup_path)

            self.logger.info(f"Full backup completed: {backup_id}")
            return metadata

        except Exception as e:
            self.logger.error(f"Full backup failed: {e}")
            # Cleanup on failure
            shutil.rmtree(temp_dir, ignore_errors=True)
            return None

    def create_incremental_backup(self, description: str = "") -> Optional[BackupMetadata]:
        """Create incremental backup since last backup"""
        self.logger.info("Starting incremental backup")

        # Find last backup date
        last_backup_date = self._get_last_backup_date()
        if not last_backup_date:
            self.logger.info("No previous backup found, creating full backup")
            return self.create_full_backup("Initial full backup")

        backup_id = f"incremental_{int(time.time())}"

        try:
            source_dirs = ["data", "cache", "logs", "config"]
            existing_dirs = [d for d in source_dirs if os.path.exists(d)]

            fs_backup_path = self.fs_manager.create_incremental_backup(
                existing_dirs, backup_id, last_backup_date
            )

            if not fs_backup_path:
                raise Exception("Incremental backup failed")

            # Process backup
            final_backup_path = self._process_backup(fs_backup_path, backup_id)

            # Create metadata
            metadata = self._create_backup_metadata(
                backup_id, "incremental", final_backup_path, description
            )

            # Save metadata
            self._save_backup_metadata(metadata)

            # Upload to cloud if enabled
            if self.config.cloud_backup_enabled:
                cloud_key = f"backups/{backup_id}.backup"
                self.cloud_manager.upload_backup(final_backup_path, cloud_key)

            # Cleanup
            if fs_backup_path != final_backup_path:
                os.remove(fs_backup_path)

            self.logger.info(f"Incremental backup completed: {backup_id}")
            return metadata

        except Exception as e:
            self.logger.error(f"Incremental backup failed: {e}")
            return None

    def _process_backup(self, backup_path: str, backup_id: str) -> str:
        """Process backup with compression and encryption"""
        processed_path = backup_path

        # Encrypt if enabled
        if self.config.encryption_enabled:
            encrypted_path = f"{backup_path}.encrypted"
            self.encryption_manager.encrypt_file(backup_path, encrypted_path)
            if backup_path != processed_path:
                os.remove(processed_path)
            processed_path = encrypted_path

        return processed_path

    def _create_backup_metadata(self, backup_id: str, backup_type: str,
                                backup_path: str, description: str) -> BackupMetadata:
        """Create backup metadata"""
        import hashlib

        # Calculate checksum
        hasher = hashlib.sha256()
        with open(backup_path, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hasher.update(chunk)
        checksum = hasher.hexdigest()

        # Get file info
        stat = os.stat(backup_path)

        return BackupMetadata(
            backup_id=backup_id,
            timestamp=datetime.now(),
            backup_type=backup_type,
            size_bytes=stat.st_size,
            files_count=1,  # Simplified for archive
            checksum=checksum,
            encrypted=self.config.encryption_enabled,
            compressed=self.config.compression_enabled,
            database_version="1.0",  # Would get from actual DB
            application_version="2.0",  # Would get from app
            description=description
        )

    def _save_backup_metadata(self, metadata: BackupMetadata):
        """Save backup metadata"""
        metadata_path = os.path.join(
            self.config.backup_directory,
            f"{metadata.backup_id}.metadata.json"
        )

        metadata_dict = asdict(metadata)
        metadata_dict['timestamp'] = metadata.timestamp.isoformat()

        with open(metadata_path, 'w') as f:
            json.dump(metadata_dict, f, indent=2)

    def _get_last_backup_date(self) -> Optional[datetime]:
        """Get date of last backup"""
        try:
            metadata_files = []
            for file in os.listdir(self.config.backup_directory):
                if file.endswith('.metadata.json'):
                    metadata_files.append(file)

            if not metadata_files:
                return None

            # Get most recent metadata file
            latest_file = max(metadata_files, key=lambda x: os.path.getctime(
                os.path.join(self.config.backup_directory, x)
            ))

            metadata_path = os.path.join(self.config.backup_directory, latest_file)
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)

            return datetime.fromisoformat(metadata['timestamp'])

        except Exception as e:
            self.logger.error(f"Failed to get last backup date: {e}")
            return None

    def list_backups(self) -> List[BackupMetadata]:
        """List all available backups"""
        backups = []

        try:
            for file in os.listdir(self.config.backup_directory):
                if file.endswith('.metadata.json'):
                    metadata_path = os.path.join(self.config.backup_directory, file)
                    with open(metadata_path, 'r') as f:
                        metadata_dict = json.load(f)

                    metadata_dict['timestamp'] = datetime.fromisoformat(metadata_dict['timestamp'])
                    metadata = BackupMetadata(**metadata_dict)
                    backups.append(metadata)

            # Sort by timestamp
            backups.sort(key=lambda x: x.timestamp, reverse=True)

        except Exception as e:
            self.logger.error(f"Failed to list backups: {e}")

        return backups

    def restore_backup(self, backup_id: str, restore_dir: str = "") -> bool:
        """Restore system from backup"""
        self.logger.info(f"Starting restore from backup: {backup_id}")

        try:
            # Find backup metadata
            metadata_path = os.path.join(
                self.config.backup_directory,
                f"{backup_id}.metadata.json"
            )

            if not os.path.exists(metadata_path):
                raise Exception(f"Backup metadata not found: {backup_id}")

            with open(metadata_path, 'r') as f:
                metadata_dict = json.load(f)

            # Find backup file
            backup_extensions = ['.backup', '.tar.gz', '.tar.gz.encrypted']
            backup_path = None

            for ext in backup_extensions:
                potential_path = os.path.join(self.config.backup_directory, f"{backup_id}{ext}")
                if os.path.exists(potential_path):
                    backup_path = potential_path
                    break

            if not backup_path:
                raise Exception(f"Backup file not found: {backup_id}")

            # Create restore directory
            if not restore_dir:
                restore_dir = os.path.join(self.config.backup_directory, f"restore_{backup_id}")

            os.makedirs(restore_dir, exist_ok=True)

            # Process backup (decrypt, decompress)
            processed_path = self._process_restore(backup_path, backup_id)

            # Extract backup
            if not self.fs_manager.extract_backup(processed_path, restore_dir):
                raise Exception("Failed to extract backup")

            # Cleanup temporary files
            if processed_path != backup_path:
                os.remove(processed_path)

            self.logger.info(f"Backup restored to: {restore_dir}")
            return True

        except Exception as e:
            self.logger.error(f"Backup restore failed: {e}")
            return False

    def _process_restore(self, backup_path: str, backup_id: str) -> str:
        """Process backup for restoration (decrypt, decompress)"""
        processed_path = backup_path

        # Decrypt if needed
        if backup_path.endswith('.encrypted'):
            decrypted_path = backup_path.replace('.encrypted', '')
            self.encryption_manager.decrypt_file(backup_path, decrypted_path)
            processed_path = decrypted_path

        return processed_path

    def cleanup_old_backups(self):
        """Remove old backups based on retention policy"""
        self.logger.info("Starting backup cleanup")

        try:
            cutoff_date = datetime.now() - timedelta(days=self.config.retention_days)

            for file in os.listdir(self.config.backup_directory):
                file_path = os.path.join(self.config.backup_directory, file)

                if os.path.isfile(file_path):
                    file_mtime = datetime.fromtimestamp(os.path.getmtime(file_path))

                    if file_mtime < cutoff_date:
                        os.remove(file_path)
                        self.logger.info(f"Removed old backup file: {file}")

            self.logger.info("Backup cleanup completed")

        except Exception as e:
            self.logger.error(f"Backup cleanup failed: {e}")

    def verify_backup(self, backup_id: str) -> bool:
        """Verify backup integrity"""
        try:
            # Load metadata
            metadata_path = os.path.join(
                self.config.backup_directory,
                f"{backup_id}.metadata.json"
            )

            with open(metadata_path, 'r') as f:
                metadata_dict = json.load(f)

            # Find backup file
            backup_path = None
            for ext in ['.backup', '.tar.gz', '.tar.gz.encrypted']:
                potential_path = os.path.join(self.config.backup_directory, f"{backup_id}{ext}")
                if os.path.exists(potential_path):
                    backup_path = potential_path
                    break

            if not backup_path:
                return False

            # Verify checksum
            import hashlib
            hasher = hashlib.sha256()
            with open(backup_path, 'rb') as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hasher.update(chunk)

            calculated_checksum = hasher.hexdigest()
            stored_checksum = metadata_dict['checksum']

            is_valid = calculated_checksum == stored_checksum

            if is_valid:
                self.logger.info(f"Backup verification successful: {backup_id}")
            else:
                self.logger.error(f"Backup verification failed: {backup_id}")

            return is_valid

        except Exception as e:
            self.logger.error(f"Backup verification error: {e}")
            return False

    def start_scheduler(self):
        """Start backup scheduler in background thread"""

        def run_scheduler():
            while True:
                schedule.run_pending()
                time.sleep(60)  # Check every minute

        scheduler_thread = threading.Thread(target=run_scheduler, daemon=True)
        scheduler_thread.start()
        self.logger.info("Backup scheduler started")

    def get_backup_status(self) -> Dict[str, Any]:
        """Get backup system status"""
        backups = self.list_backups()

        total_size = sum(
            os.path.getsize(os.path.join(self.config.backup_directory, f"{b.backup_id}.tar.gz"))
            for b in backups
            if os.path.exists(os.path.join(self.config.backup_directory, f"{b.backup_id}.tar.gz"))
        )

        return {
            'total_backups': len(backups),
            'latest_backup': backups[0].timestamp.isoformat() if backups else None,
            'oldest_backup': backups[-1].timestamp.isoformat() if backups else None,
            'total_size_mb': round(total_size / (1024 * 1024), 2),
            'retention_days': self.config.retention_days,
            'cloud_backup_enabled': self.config.cloud_backup_enabled,
            'encryption_enabled': self.config.encryption_enabled,
            'scheduler_active': True  # Would check actual scheduler status
        }


# Global backup manager instance
_backup_manager = None


def get_backup_manager(config: Optional[BackupConfig] = None) -> BackupManager:
    """Get global backup manager instance"""
    global _backup_manager

    if _backup_manager is None:
        if config is None:
            config = BackupConfig()
        _backup_manager = BackupManager(config)

    return _backup_manager


def init_backup_system(app, config_manager):
    """Initialize backup system for Flask app"""
    backup_config = BackupConfig(
        backup_directory=app.config.get('BACKUP_DIRECTORY', 'backups'),
        retention_days=app.config.get('BACKUP_RETENTION_DAYS', 30),
        cloud_backup_enabled=app.config.get('CLOUD_BACKUP_ENABLED', False),
        bucket_name=app.config.get('BACKUP_BUCKET_NAME', ''),
        aws_access_key=app.config.get('AWS_ACCESS_KEY_ID', ''),
        aws_secret_key=app.config.get('AWS_SECRET_ACCESS_KEY', ''),
        aws_region=app.config.get('AWS_REGION', 'us-east-1')
    )

    backup_manager = get_backup_manager(backup_config)
    backup_manager.start_scheduler()

    # Store in app context
    app.backup_manager = backup_manager

    return backup_manager