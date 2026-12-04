//! Persistent validation task queue for DFT/NEB/VQE jobs.

use std::collections::VecDeque;

#[derive(Debug, Default)]
pub struct ValidationTaskQueue<T> {
    queue: VecDeque<T>,
}

impl<T> ValidationTaskQueue<T> {
    pub fn push(&mut self, task: T) {
        self.queue.push_back(task);
    }

    pub fn pop(&mut self) -> Option<T> {
        self.queue.pop_front()
    }

    pub fn len(&self) -> usize {
        self.queue.len()
    }

    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }
}
