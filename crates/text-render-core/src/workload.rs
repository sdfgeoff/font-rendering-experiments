#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkloadKind {
    SizeLadder,
    LoremIpsum,
}

#[derive(Clone, Debug)]
pub struct Workload {
    pub name: &'static str,
    pub kind: WorkloadKind,
    pub runs: Vec<TextRun>,
}

#[derive(Clone, Debug)]
pub struct TextRun {
    pub text: String,
    pub px: f32,
}

impl Workload {
    pub fn scaled(&self, factor: f32) -> Self {
        let mut scaled = self.clone();
        for run in &mut scaled.runs {
            run.px *= factor;
        }
        scaled
    }

    pub fn size_ladder() -> Self {
        let sample = "Hamburgefontsiv 0123456789 — Åßﬁ العربية 日本語";
        let sizes = [6.0, 8.0, 10.0, 12.0, 16.0, 24.0, 48.0, 96.0, 256.0, 1024.0];
        Self {
            name: "Size ladder",
            kind: WorkloadKind::SizeLadder,
            runs: sizes
                .into_iter()
                .map(|px| TextRun {
                    text: sample.to_owned(),
                    px,
                })
                .collect(),
        }
    }

    pub fn lorem(paragraphs: usize, px: f32) -> Self {
        const PARAGRAPH: &str = "Lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. ";
        Self {
            name: "Lorem ipsum",
            kind: WorkloadKind::LoremIpsum,
            runs: vec![TextRun {
                text: PARAGRAPH.repeat(paragraphs),
                px,
            }],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaling_preserves_source_workload() {
        let source = Workload::size_ladder();
        let scaled = source.scaled(2.0);
        assert_eq!(scaled.runs[0].px, source.runs[0].px * 2.0);
        assert_eq!(source.runs[0].px, 6.0);
        assert_eq!(scaled.runs[0].text, source.runs[0].text);
    }
}
