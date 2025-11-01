import asyncio
import json
import logging
import time
import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Callable, Union
from dataclasses import dataclass, asdict
from enum import Enum
import threading
import queue
from concurrent.futures import ThreadPoolExecutor, as_completed
import pickle
import traceback
from collections import deque, defaultdict

# Optional Redis import
try:
    import redis

    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    logging.warning("Redis not available. Task queue will use in-memory fallback.")


class TaskStatus(Enum):
    """Task status enumeration"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    RETRY = "retry"


class TaskPriority(Enum):
    """Task priority levels"""
    LOW = 1
    NORMAL = 2
    HIGH = 3
    CRITICAL = 4


@dataclass
class Task:
    """Task data structure"""
    task_id: str
    task_type: str
    payload: Dict[str, Any]
    priority: TaskPriority = TaskPriority.NORMAL
    max_retries: int = 3
    retry_count: int = 0
    status: TaskStatus = TaskStatus.PENDING
    created_at: datetime = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    result: Optional[Any] = None
    error: Optional[str] = None
    worker_id: Optional[str] = None

    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now()


class TaskQueue:
    """Redis-based task queue with priority support"""

    def __init__(self, redis_client, queue_name: str = "news_analysis_queue"):
        self.redis_client = redis_client
        self.queue_name = queue_name
        self.logger = logging.getLogger(__name__)

        # Queue keys for different priorities
        self.priority_queues = {
            TaskPriority.CRITICAL: f"{queue_name}:critical",
            TaskPriority.HIGH: f"{queue_name}:high",
            TaskPriority.NORMAL: f"{queue_name}:normal",
            TaskPriority.LOW: f"{queue_name}:low"
        }

        # Task storage
        self.task_storage_key = f"{queue_name}:tasks"
        self.result_storage_key = f"{queue_name}:results"

    def enqueue(self, task: Task) -> str:
        """Add task to queue"""
        try:
            # Store task data
            task_data = self._serialize_task(task)
            self.redis_client.hset(self.task_storage_key, task.task_id, task_data)

            # Add to appropriate priority queue
            queue_key = self.priority_queues[task.priority]
            self.redis_client.lpush(queue_key, task.task_id)

            # Set expiration for task data (24 hours)
            self.redis_client.expire(f"{self.task_storage_key}:{task.task_id}", 86400)

            self.logger.info(f"Task enqueued: {task.task_id} (priority: {task.priority.name})")
            return task.task_id

        except Exception as e:
            self.logger.error(f"Failed to enqueue task: {e}")
            raise

    def dequeue(self, worker_id: str, timeout: int = 5) -> Optional[Task]:
        """Get next task from queue (blocking)"""
        try:
            # Check priority queues in order
            for priority in [TaskPriority.CRITICAL, TaskPriority.HIGH, TaskPriority.NORMAL, TaskPriority.LOW]:
                queue_key = self.priority_queues[priority]

                # Non-blocking check first
                task_id = self.redis_client.rpop(queue_key)
                if task_id:
                    return self._get_and_claim_task(task_id.decode(), worker_id)

            # If no tasks available, use blocking pop on normal priority queue
            result = self.redis_client.brpop(
                [self.priority_queues[TaskPriority.NORMAL]],
                timeout=timeout
            )

            if result:
                _, task_id = result
                return self._get_and_claim_task(task_id.decode(), worker_id)

            return None

        except Exception as e:
            self.logger.error(f"Failed to dequeue task: {e}")
            return None

    def _get_and_claim_task(self, task_id: str, worker_id: str) -> Optional[Task]:
        """Get task and claim it for worker"""
        try:
            # Get task data
            task_data = self.redis_client.hget(self.task_storage_key, task_id)
            if not task_data:
                self.logger.warning(f"Task data not found: {task_id}")
                return None

            # Deserialize task
            task = self._deserialize_task(task_data)

            # Claim task
            task.status = TaskStatus.RUNNING
            task.started_at = datetime.now()
            task.worker_id = worker_id

            # Update task in storage
            updated_data = self._serialize_task(task)
            self.redis_client.hset(self.task_storage_key, task_id, updated_data)

            return task

        except Exception as e:
            self.logger.error(f"Failed to get and claim task {task_id}: {e}")
            return None

    def complete_task(self, task: Task, result: Any = None):
        """Mark task as completed"""
        try:
            task.status = TaskStatus.COMPLETED
            task.completed_at = datetime.now()
            task.result = result

            # Update task in storage
            task_data = self._serialize_task(task)
            self.redis_client.hset(self.task_storage_key, task.task_id, task_data)

            # Store result separately for easy access
            if result is not None:
                result_data = pickle.dumps(result)
                self.redis_client.hset(self.result_storage_key, task.task_id, result_data)
                self.redis_client.expire(f"{self.result_storage_key}:{task.task_id}", 3600)  # 1 hour

            self.logger.info(f"Task completed: {task.task_id}")

        except Exception as e:
            self.logger.error(f"Failed to complete task {task.task_id}: {e}")

    def fail_task(self, task: Task, error: str):
        """Mark task as failed and handle retries"""
        try:
            task.error = error
            task.completed_at = datetime.now()

            # Check if we should retry
            if task.retry_count < task.max_retries:
                task.retry_count += 1
                task.status = TaskStatus.RETRY
                task.started_at = None
                task.worker_id = None

                # Re-enqueue with delay
                delay = min(60 * (2 ** task.retry_count), 3600)  # Exponential backoff, max 1 hour
                self._schedule_retry(task, delay)

                self.logger.info(f"Task scheduled for retry {task.retry_count}/{task.max_retries}: {task.task_id}")
            else:
                task.status = TaskStatus.FAILED
                self.logger.error(f"Task failed permanently: {task.task_id} - {error}")

            # Update task in storage
            task_data = self._serialize_task(task)
            self.redis_client.hset(self.task_storage_key, task.task_id, task_data)

        except Exception as e:
            self.logger.error(f"Failed to handle task failure {task.task_id}: {e}")

    def _schedule_retry(self, task: Task, delay: int):
        """Schedule task retry after delay"""
        retry_time = time.time() + delay
        retry_key = f"{self.queue_name}:retry"

        # Store retry information
        retry_data = {
            'task_id': task.task_id,
            'retry_time': retry_time,
            'priority': task.priority.value
        }

        self.redis_client.zadd(retry_key, {json.dumps(retry_data): retry_time})

    def process_retries(self):
        """Process scheduled retries"""
        retry_key = f"{self.queue_name}:retry"
        current_time = time.time()

        # Get tasks ready for retry
        retry_items = self.redis_client.zrangebyscore(retry_key, 0, current_time)

        for item in retry_items:
            try:
                retry_data = json.loads(item)
                task_id = retry_data['task_id']
                priority = TaskPriority(retry_data['priority'])

                # Move back to appropriate queue
                queue_key = self.priority_queues[priority]
                self.redis_client.lpush(queue_key, task_id)

                # Remove from retry queue
                self.redis_client.zrem(retry_key, item)

                self.logger.info(f"Task requeued for retry: {task_id}")

            except Exception as e:
                self.logger.error(f"Failed to process retry: {e}")

    def get_task_status(self, task_id: str) -> Optional[Task]:
        """Get current task status"""
        try:
            task_data = self.redis_client.hget(self.task_storage_key, task_id)
            if task_data:
                return self._deserialize_task(task_data)
            return None
        except Exception as e:
            self.logger.error(f"Failed to get task status {task_id}: {e}")
            return None

    def get_task_result(self, task_id: str) -> Any:
        """Get task result"""
        try:
            result_data = self.redis_client.hget(self.result_storage_key, task_id)
            if result_data:
                return pickle.loads(result_data)
            return None
        except Exception as e:
            self.logger.error(f"Failed to get task result {task_id}: {e}")
            return None

    def get_queue_stats(self) -> Dict[str, Any]:
        """Get queue statistics"""
        stats = {
            'queue_lengths': {},
            'total_tasks': 0,
            'retry_queue_length': 0
        }

        try:
            # Queue lengths by priority
            for priority, queue_key in self.priority_queues.items():
                length = self.redis_client.llen(queue_key)
                stats['queue_lengths'][priority.name] = length
                stats['total_tasks'] += length

            # Retry queue length
            retry_key = f"{self.queue_name}:retry"
            stats['retry_queue_length'] = self.redis_client.zcard(retry_key)

            # Task storage stats
            stats['stored_tasks'] = self.redis_client.hlen(self.task_storage_key)

        except Exception as e:
            self.logger.error(f"Failed to get queue stats: {e}")

        return stats

    def _serialize_task(self, task: Task) -> str:
        """Serialize task to JSON"""
        task_dict = asdict(task)

        # Convert datetime objects to ISO strings
        for field in ['created_at', 'started_at', 'completed_at']:
            if task_dict[field]:
                task_dict[field] = task_dict[field].isoformat()

        # Convert enums to values
        task_dict['priority'] = task.priority.value
        task_dict['status'] = task.status.value

        return json.dumps(task_dict)

    def _deserialize_task(self, task_data: Union[str, bytes]) -> Task:
        """Deserialize task from JSON"""
        if isinstance(task_data, bytes):
            task_data = task_data.decode()

        task_dict = json.loads(task_data)

        # Convert ISO strings back to datetime objects
        for field in ['created_at', 'started_at', 'completed_at']:
            if task_dict[field]:
                task_dict[field] = datetime.fromisoformat(task_dict[field])

        # Convert values back to enums
        task_dict['priority'] = TaskPriority(task_dict['priority'])
        task_dict['status'] = TaskStatus(task_dict['status'])

        return Task(**task_dict)


class InMemoryTaskQueue:
    """In-memory task queue fallback when Redis is not available"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.tasks = {}  # task_id -> Task
        self.results = {}  # task_id -> result
        self.queues = {
            TaskPriority.CRITICAL: deque(),
            TaskPriority.HIGH: deque(),
            TaskPriority.NORMAL: deque(),
            TaskPriority.LOW: deque()
        }
        self.retry_queue = []  # List of (retry_time, task_id, priority)
        self.lock = threading.Lock()

    def enqueue(self, task: Task) -> str:
        """Add task to queue"""
        with self.lock:
            self.tasks[task.task_id] = task
            self.queues[task.priority].append(task.task_id)

        self.logger.info(f"Task enqueued: {task.task_id} (priority: {task.priority.name})")
        return task.task_id

    def dequeue(self, worker_id: str, timeout: int = 5) -> Optional[Task]:
        """Get next task from queue"""
        end_time = time.time() + timeout

        while time.time() < end_time:
            with self.lock:
                # Check priority queues in order
                for priority in [TaskPriority.CRITICAL, TaskPriority.HIGH,
                                 TaskPriority.NORMAL, TaskPriority.LOW]:
                    if self.queues[priority]:
                        task_id = self.queues[priority].popleft()
                        task = self.tasks.get(task_id)
                        if task:
                            task.status = TaskStatus.RUNNING
                            task.started_at = datetime.now()
                            task.worker_id = worker_id
                            return task

            time.sleep(0.1)  # Short sleep before retry

        return None

    def complete_task(self, task: Task, result: Any = None):
        """Mark task as completed"""
        with self.lock:
            task.status = TaskStatus.COMPLETED
            task.completed_at = datetime.now()
            task.result = result

            if result is not None:
                self.results[task.task_id] = result

        self.logger.info(f"Task completed: {task.task_id}")

    def fail_task(self, task: Task, error: str):
        """Mark task as failed and handle retries"""
        task.error = error
        task.completed_at = datetime.now()

        # Check if we should retry
        if task.retry_count < task.max_retries:
            task.retry_count += 1
            task.status = TaskStatus.RETRY
            task.started_at = None
            task.worker_id = None

            # Schedule retry
            delay = min(60 * (2 ** task.retry_count), 3600)
            retry_time = time.time() + delay

            with self.lock:
                self.retry_queue.append((retry_time, task.task_id, task.priority))

            self.logger.info(f"Task scheduled for retry {task.retry_count}/{task.max_retries}: {task.task_id}")
        else:
            task.status = TaskStatus.FAILED
            self.logger.error(f"Task failed permanently: {task.task_id} - {error}")

    def process_retries(self):
        """Process scheduled retries"""
        current_time = time.time()
        ready_retries = []

        with self.lock:
            # Find retries ready to process
            remaining_retries = []
            for retry_time, task_id, priority in self.retry_queue:
                if retry_time <= current_time:
                    ready_retries.append((task_id, priority))
                else:
                    remaining_retries.append((retry_time, task_id, priority))

            self.retry_queue = remaining_retries

            # Re-enqueue ready tasks
            for task_id, priority in ready_retries:
                self.queues[priority].append(task_id)
                self.logger.info(f"Task requeued for retry: {task_id}")

    def get_task_status(self, task_id: str) -> Optional[Task]:
        """Get current task status"""
        return self.tasks.get(task_id)

    def get_task_result(self, task_id: str) -> Any:
        """Get task result"""
        return self.results.get(task_id)

    def get_queue_stats(self) -> Dict[str, Any]:
        """Get queue statistics"""
        with self.lock:
            return {
                'queue_lengths': {
                    priority.name: len(self.queues[priority])
                    for priority in TaskPriority
                },
                'total_tasks': sum(len(q) for q in self.queues.values()),
                'retry_queue_length': len(self.retry_queue),
                'stored_tasks': len(self.tasks)
            }


class InMemoryTaskScheduler:
    """In-memory task scheduler fallback"""

    def __init__(self, task_queue):
        self.task_queue = task_queue
        self.logger = logging.getLogger(__name__)
        self.scheduled_tasks = {}
        self.scheduler_thread = None
        self.is_running = False

    def schedule_periodic_task(self, task_type: str, payload: Dict[str, Any],
                               interval_seconds: int, priority: TaskPriority = TaskPriority.NORMAL):
        """Schedule a task to run periodically"""
        schedule_id = f"periodic_{task_type}_{uuid.uuid4().hex[:8]}"

        self.scheduled_tasks[schedule_id] = {
            'task_type': task_type,
            'payload': payload,
            'interval_seconds': interval_seconds,
            'priority': priority,
            'last_run': None,
            'next_run': datetime.now() + timedelta(seconds=interval_seconds)
        }

        self.logger.info(f"Scheduled periodic task: {schedule_id} (interval: {interval_seconds}s)")
        return schedule_id

    def start_scheduler(self):
        """Start the task scheduler"""
        if self.is_running:
            return

        self.is_running = True
        self.scheduler_thread = threading.Thread(target=self._run_scheduler, daemon=True)
        self.scheduler_thread.start()

        self.logger.info("Task scheduler started")

    def stop_scheduler(self):
        """Stop the task scheduler"""
        self.is_running = False
        if self.scheduler_thread:
            self.scheduler_thread.join(timeout=5)

    def _run_scheduler(self):
        """Run the scheduler loop"""
        while self.is_running:
            try:
                current_time = datetime.now()

                for schedule_id, schedule_info in self.scheduled_tasks.items():
                    if current_time >= schedule_info['next_run']:
                        self._execute_scheduled_task(schedule_id, schedule_info)

                time.sleep(10)  # Check every 10 seconds

            except Exception as e:
                self.logger.error(f"Scheduler error: {e}")
                time.sleep(30)

    def _execute_scheduled_task(self, schedule_id: str, schedule_info: Dict):
        """Execute a scheduled task"""
        try:
            # Create task
            task = Task(
                task_id=f"{schedule_id}_{int(time.time())}",
                task_type=schedule_info['task_type'],
                payload=schedule_info['payload'],
                priority=schedule_info['priority']
            )

            # Enqueue task
            self.task_queue.enqueue(task)

            # Update schedule
            schedule_info['last_run'] = datetime.now()
            schedule_info['next_run'] = datetime.now() + timedelta(
                seconds=schedule_info['interval_seconds']
            )

            self.logger.info(f"Executed scheduled task: {schedule_id}")

        except Exception as e:
            self.logger.error(f"Failed to execute scheduled task {schedule_id}: {e}")


class TaskWorker:
    """Worker process for executing tasks"""

    def __init__(self, worker_id: str, task_queue: TaskQueue, task_handlers: Dict[str, Callable]):
        self.worker_id = worker_id
        self.task_queue = task_queue
        self.task_handlers = task_handlers
        self.logger = logging.getLogger(__name__)

        self.is_running = False
        self.current_task = None
        self.processed_tasks = 0
        self.failed_tasks = 0
        self.start_time = None

    def start(self):
        """Start worker process"""
        self.is_running = True
        self.start_time = datetime.now()

        self.logger.info(f"Worker {self.worker_id} starting...")

        while self.is_running:
            try:
                # Get next task
                task = self.task_queue.dequeue(self.worker_id, timeout=5)

                if task:
                    self.current_task = task
                    self._process_task(task)
                    self.current_task = None

                # Process retries periodically
                if self.processed_tasks % 10 == 0:
                    self.task_queue.process_retries()

            except KeyboardInterrupt:
                self.logger.info(f"Worker {self.worker_id} interrupted")
                break
            except Exception as e:
                self.logger.error(f"Worker {self.worker_id} error: {e}")
                time.sleep(1)

        self.logger.info(f"Worker {self.worker_id} stopped")

    def stop(self):
        """Stop worker process"""
        self.is_running = False

    def _process_task(self, task: Task):
        """Process a single task"""
        try:
            self.logger.info(f"Processing task {task.task_id} of type {task.task_type}")

            # Get handler for task type
            handler = self.task_handlers.get(task.task_type)
            if not handler:
                raise ValueError(f"No handler found for task type: {task.task_type}")

            # Execute task
            result = handler(task.payload)

            # Mark as completed
            self.task_queue.complete_task(task, result)
            self.processed_tasks += 1

            self.logger.info(f"Task {task.task_id} completed successfully")

        except Exception as e:
            error_msg = f"Task {task.task_id} failed: {str(e)}\n{traceback.format_exc()}"
            self.logger.error(error_msg)

            self.task_queue.fail_task(task, str(e))
            self.failed_tasks += 1

    def get_stats(self) -> Dict[str, Any]:
        """Get worker statistics"""
        uptime = datetime.now() - self.start_time if self.start_time else timedelta(0)

        return {
            'worker_id': self.worker_id,
            'is_running': self.is_running,
            'processed_tasks': self.processed_tasks,
            'failed_tasks': self.failed_tasks,
            'success_rate': (self.processed_tasks / max(self.processed_tasks + self.failed_tasks, 1)) * 100,
            'uptime_seconds': uptime.total_seconds(),
            'current_task': self.current_task.task_id if self.current_task else None
        }


class TaskScheduler:
    """Schedule and manage periodic tasks"""

    def __init__(self, task_queue: TaskQueue):
        self.task_queue = task_queue
        self.logger = logging.getLogger(__name__)
        self.scheduled_tasks = {}
        self.scheduler_thread = None
        self.is_running = False

    def schedule_periodic_task(self, task_type: str, payload: Dict[str, Any],
                               interval_seconds: int, priority: TaskPriority = TaskPriority.NORMAL):
        """Schedule a task to run periodically"""
        schedule_id = f"periodic_{task_type}_{uuid.uuid4().hex[:8]}"

        self.scheduled_tasks[schedule_id] = {
            'task_type': task_type,
            'payload': payload,
            'interval_seconds': interval_seconds,
            'priority': priority,
            'last_run': None,
            'next_run': datetime.now() + timedelta(seconds=interval_seconds)
        }

        self.logger.info(f"Scheduled periodic task: {schedule_id} (interval: {interval_seconds}s)")
        return schedule_id

    def start_scheduler(self):
        """Start the task scheduler"""
        if self.is_running:
            return

        self.is_running = True
        self.scheduler_thread = threading.Thread(target=self._run_scheduler, daemon=True)
        self.scheduler_thread.start()

        self.logger.info("Task scheduler started")

    def stop_scheduler(self):
        """Stop the task scheduler"""
        self.is_running = False
        if self.scheduler_thread:
            self.scheduler_thread.join(timeout=5)

    def _run_scheduler(self):
        """Run the scheduler loop"""
        while self.is_running:
            try:
                current_time = datetime.now()

                for schedule_id, schedule_info in self.scheduled_tasks.items():
                    if current_time >= schedule_info['next_run']:
                        self._execute_scheduled_task(schedule_id, schedule_info)

                time.sleep(10)  # Check every 10 seconds

            except Exception as e:
                self.logger.error(f"Scheduler error: {e}")
                time.sleep(30)

    def _execute_scheduled_task(self, schedule_id: str, schedule_info: Dict):
        """Execute a scheduled task"""
        try:
            # Create task
            task = Task(
                task_id=f"{schedule_id}_{int(time.time())}",
                task_type=schedule_info['task_type'],
                payload=schedule_info['payload'],
                priority=schedule_info['priority']
            )

            # Enqueue task
            self.task_queue.enqueue(task)

            # Update schedule
            schedule_info['last_run'] = datetime.now()
            schedule_info['next_run'] = datetime.now() + timedelta(
                seconds=schedule_info['interval_seconds']
            )

            self.logger.info(f"Executed scheduled task: {schedule_id}")

        except Exception as e:
            self.logger.error(f"Failed to execute scheduled task {schedule_id}: {e}")


class AsyncTaskManager:
    """Main task management system"""

    def __init__(self, redis_url: str = "redis://localhost:6379/1"):
        self.logger = logging.getLogger(__name__)
        self.redis_available = False

        # Try to initialize Redis client
        if REDIS_AVAILABLE:
            try:
                self.redis_client = redis.from_url(redis_url, decode_responses=False)
                self.redis_client.ping()
                self.redis_available = True
                self.logger.info("Redis connection established")
            except Exception as e:
                self.logger.warning(f"Redis not available, using in-memory fallback: {e}")
                self.redis_client = None
                self.redis_available = False
        else:
            self.logger.warning("Redis library not installed, using in-memory fallback")
            self.redis_client = None
            self.redis_available = False

        # Initialize components
        if self.redis_available:
            self.task_queue = TaskQueue(self.redis_client)
            self.task_scheduler = TaskScheduler(self.task_queue)
        else:
            # Use in-memory alternatives
            self.task_queue = InMemoryTaskQueue()
            self.task_scheduler = InMemoryTaskScheduler(self.task_queue)

        # Task handlers registry
        self.task_handlers = {}

        # Worker pool
        self.workers = []
        self.worker_threads = []

        # Register default task handlers
        self._register_default_handlers()

    def _register_default_handlers(self):
        """Register default task handlers"""

        def analyze_news_handler(payload: Dict[str, Any]) -> Dict[str, Any]:
            """Handler for news analysis tasks"""
            query = payload.get('query')
            max_articles = payload.get('max_articles', 25)

            # This would integrate with your analysis system
            # For demo, return a simple result
            return {
                'query': query,
                'articles_analyzed': max_articles,
                'timestamp': datetime.now().isoformat(),
                'status': 'completed'
            }

        def backup_handler(payload: Dict[str, Any]) -> Dict[str, Any]:
            """Handler for backup tasks"""
            backup_type = payload.get('backup_type', 'incremental')

            # This would integrate with your backup system
            return {
                'backup_type': backup_type,
                'backup_id': f"backup_{int(time.time())}",
                'timestamp': datetime.now().isoformat(),
                'status': 'completed'
            }

        def cleanup_handler(payload: Dict[str, Any]) -> Dict[str, Any]:
            """Handler for cleanup tasks"""
            cleanup_type = payload.get('cleanup_type', 'cache')

            # This would integrate with your cleanup system
            return {
                'cleanup_type': cleanup_type,
                'items_cleaned': 0,
                'timestamp': datetime.now().isoformat(),
                'status': 'completed'
            }

        self.register_handler('analyze_news', analyze_news_handler)
        self.register_handler('backup', backup_handler)
        self.register_handler('cleanup', cleanup_handler)

    def register_handler(self, task_type: str, handler: Callable):
        """Register a task handler"""
        self.task_handlers[task_type] = handler
        self.logger.info(f"Registered handler for task type: {task_type}")

    def submit_task(self, task_type: str, payload: Dict[str, Any],
                    priority: TaskPriority = TaskPriority.NORMAL,
                    max_retries: int = 3) -> str:
        """Submit a task for processing"""
        task = Task(
            task_id=f"{task_type}_{uuid.uuid4().hex}",
            task_type=task_type,
            payload=payload,
            priority=priority,
            max_retries=max_retries
        )

        return self.task_queue.enqueue(task)

    def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Get task status"""
        task = self.task_queue.get_task_status(task_id)
        if task:
            return {
                'task_id': task.task_id,
                'status': task.status.value,
                'created_at': task.created_at.isoformat(),
                'started_at': task.started_at.isoformat() if task.started_at else None,
                'completed_at': task.completed_at.isoformat() if task.completed_at else None,
                'error': task.error,
                'retry_count': task.retry_count,
                'max_retries': task.max_retries,
                'worker_id': task.worker_id
            }
        return None

    def get_task_result(self, task_id: str) -> Any:
        """Get task result"""
        return self.task_queue.get_task_result(task_id)

    def start_workers(self, num_workers: int = 2):
        """Start worker processes"""
        for i in range(num_workers):
            worker_id = f"worker_{i}_{uuid.uuid4().hex[:8]}"
            worker = TaskWorker(worker_id, self.task_queue, self.task_handlers)

            worker_thread = threading.Thread(target=worker.start, daemon=True)
            worker_thread.start()

            self.workers.append(worker)
            self.worker_threads.append(worker_thread)

        self.logger.info(f"Started {num_workers} workers")

    def stop_workers(self):
        """Stop all workers"""
        for worker in self.workers:
            worker.stop()

        # Wait for threads to finish
        for thread in self.worker_threads:
            thread.join(timeout=5)

        self.workers.clear()
        self.worker_threads.clear()

        self.logger.info("All workers stopped")

    def start_scheduler(self):
        """Start task scheduler"""
        self.task_scheduler.start_scheduler()

    def stop_scheduler(self):
        """Stop task scheduler"""
        self.task_scheduler.stop_scheduler()

    def schedule_periodic_task(self, task_type: str, payload: Dict[str, Any],
                               interval_seconds: int,
                               priority: TaskPriority = TaskPriority.NORMAL) -> str:
        """Schedule periodic task"""
        return self.task_scheduler.schedule_periodic_task(
            task_type, payload, interval_seconds, priority
        )

    def get_system_stats(self) -> Dict[str, Any]:
        """Get system statistics"""
        queue_stats = self.task_queue.get_queue_stats()
        worker_stats = [worker.get_stats() for worker in self.workers]

        return {
            'queue_stats': queue_stats,
            'worker_stats': worker_stats,
            'total_workers': len(self.workers),
            'scheduled_tasks': len(self.task_scheduler.scheduled_tasks),
            'task_handlers': list(self.task_handlers.keys()),
            'redis_available': self.redis_available,
            'queue_backend': 'redis' if self.redis_available else 'in_memory'
        }


# Global task manager instance
_task_manager = None


def get_task_manager(redis_url: Optional[str] = None) -> AsyncTaskManager:
    """Get global task manager instance"""
    global _task_manager

    if _task_manager is None:
        redis_url = redis_url or "redis://localhost:6379/1"
        _task_manager = AsyncTaskManager(redis_url)

    return _task_manager


def init_task_system(app, num_workers: int = 2):
    """Initialize task system for Flask app"""
    redis_url = app.config.get('CELERY_BROKER_URL', 'redis://localhost:6379/1')

    task_manager = get_task_manager(redis_url)

    # Start workers and scheduler
    task_manager.start_workers(num_workers)
    task_manager.start_scheduler()

    # Schedule periodic tasks
    task_manager.schedule_periodic_task(
        'cleanup',
        {'cleanup_type': 'cache'},
        interval_seconds=3600,  # Every hour
        priority=TaskPriority.LOW
    )

    task_manager.schedule_periodic_task(
        'backup',
        {'backup_type': 'incremental'},
        interval_seconds=86400,  # Daily
        priority=TaskPriority.NORMAL
    )

    # Store in app context
    app.task_manager = task_manager

    return task_manager