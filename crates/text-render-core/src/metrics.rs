use std::{collections::BTreeMap, time::Duration};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ResourceKind {
    Texture,
    VertexBuffer,
    IndexBuffer,
    StorageBuffer,
    CpuFontData,
}

#[derive(Clone, Debug, Default)]
pub struct ResourceLedger {
    allocations: BTreeMap<(ResourceKind, String), usize>,
}

impl ResourceLedger {
    pub fn set(&mut self, kind: ResourceKind, label: impl Into<String>, bytes: usize) {
        self.allocations.insert((kind, label.into()), bytes);
    }

    pub fn remove(&mut self, kind: ResourceKind, label: &str) {
        self.allocations.remove(&(kind, label.to_owned()));
    }

    pub fn gpu_bytes(&self) -> usize {
        self.allocations
            .iter()
            .filter(|((kind, _), _)| *kind != ResourceKind::CpuFontData)
            .map(|(_, bytes)| bytes)
            .sum()
    }

    pub fn cpu_bytes(&self) -> usize {
        self.allocations
            .iter()
            .filter(|((kind, _), _)| *kind == ResourceKind::CpuFontData)
            .map(|(_, bytes)| bytes)
            .sum()
    }
}

#[derive(Clone, Debug, Default)]
pub struct FrameMetrics {
    pub cpu_prepare: Duration,
    pub cpu_submit: Duration,
    pub gpu_elapsed: Option<Duration>,
    pub glyphs: usize,
    pub draw_calls: u32,
    pub triangles: usize,
    pub gpu_bytes: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ledger_separates_cpu_and_gpu_bytes() {
        let mut ledger = ResourceLedger::default();
        ledger.set(ResourceKind::Texture, "atlas", 4096);
        ledger.set(ResourceKind::VertexBuffer, "instances", 512);
        ledger.set(ResourceKind::CpuFontData, "ttf", 1000);
        assert_eq!(ledger.gpu_bytes(), 4608);
        assert_eq!(ledger.cpu_bytes(), 1000);
    }
}
