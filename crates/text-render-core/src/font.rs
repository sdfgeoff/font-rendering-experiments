use std::{fs, path::Path, sync::Arc};

use anyhow::{Context, Result, bail};
use ttf_parser::Face;

#[derive(Clone)]
pub struct FontData {
    bytes: Arc<[u8]>,
    face_index: u32,
    summary: FontSummary,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FontSummary {
    pub family: String,
    pub glyph_count: u16,
    pub units_per_em: u16,
    pub ascender: i16,
    pub descender: i16,
}

impl FontData {
    pub fn load(path: impl AsRef<Path>, face_index: u32) -> Result<Self> {
        let path = path.as_ref();
        let bytes =
            fs::read(path).with_context(|| format!("failed to read font {}", path.display()))?;
        Self::from_bytes(bytes, face_index)
            .with_context(|| format!("failed to parse font {}", path.display()))
    }

    pub fn from_bytes(bytes: impl Into<Arc<[u8]>>, face_index: u32) -> Result<Self> {
        let bytes = bytes.into();
        let face = Face::parse(&bytes, face_index).map_err(|error| anyhow::anyhow!(error))?;
        if !face.is_variable() && face.number_of_glyphs() == 0 {
            bail!("font has no glyphs");
        }
        let family = [
            ttf_parser::name_id::TYPOGRAPHIC_FAMILY,
            ttf_parser::name_id::FAMILY,
            ttf_parser::name_id::FULL_NAME,
        ]
        .into_iter()
        .find_map(|wanted_id| {
            face.names()
                .into_iter()
                .filter(|name| name.name_id == wanted_id)
                .find_map(|name| name.to_string())
        })
            .unwrap_or_else(|| "Unknown font".to_owned());
        let summary = FontSummary {
            family,
            glyph_count: face.number_of_glyphs(),
            units_per_em: face.units_per_em(),
            ascender: face.ascender(),
            descender: face.descender(),
        };
        Ok(Self {
            bytes,
            face_index,
            summary,
        })
    }

    pub fn face(&self) -> Face<'_> {
        Face::parse(&self.bytes, self.face_index).expect("font was validated at construction")
    }

    pub fn summary(&self) -> &FontSummary {
        &self.summary
    }

    pub fn source_bytes(&self) -> usize {
        self.bytes.len()
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}
