//! Persistent validation task queue for DFT/NEB/VQE jobs.

use std::collections::VecDeque;

/// FIFO queue holding pending validation tasks of type `T`.
#[derive(Debug, Default)]
pub struct ValidationTaskQueue<T> {
    queue: VecDeque<T>,
}

impl<T> ValidationTaskQueue<T> {
    /// Enqueue a `task` at the back of the queue.
    pub fn push(&mut self, task: T) {
        self.queue.push_back(task);
    }

    /// Dequeue the next task from the front of the queue, if non-empty.
    pub fn pop(&mut self) -> Option<T> {
        self.queue.pop_front()
    }

    /// Return the number of queued tasks.
    pub fn len(&self) -> usize {
        self.queue.len()
    }

    /// Return `true` if no tasks are currently queued.
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }
}
