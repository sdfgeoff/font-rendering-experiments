//! Compile-time embedded GLSL programs with source-aware diagnostics.

use anyhow::{Result, bail};
use glow::HasContext as _;

#[derive(Clone, Copy, Debug)]
pub struct ShaderSource<'a> {
    pub kind: u32,
    pub stage: &'a str,
    pub path: &'a str,
    pub source: &'a str,
}

impl<'a> ShaderSource<'a> {
    pub const fn new(kind: u32, stage: &'a str, path: &'a str, source: &'a str) -> Self {
        Self {
            kind,
            stage,
            path,
            source,
        }
    }
}

/// Insert compile-time variant declarations immediately after the GLSL
/// version directive while retaining a complete default source file on disk.
pub fn with_defines(source: &str, defines: &[&str]) -> String {
    if defines.is_empty() {
        return source.to_owned();
    }
    match source.split_once('\n') {
        Some((version, body)) => format!("{version}\n{}\n{body}", defines.join("\n")),
        None => format!("{source}\n{}\n", defines.join("\n")),
    }
}

/// Compile and link a named program, retaining the originating file in errors.
///
/// # Safety
///
/// `gl` must refer to a current OpenGL context for the calling thread.
pub unsafe fn create_program(
    gl: &glow::Context,
    program_name: &str,
    sources: &[ShaderSource<'_>],
) -> Result<glow::Program> {
    unsafe {
        let program = gl.create_program().map_err(anyhow::Error::msg)?;
        let mut shaders = Vec::with_capacity(sources.len());
        for source in sources {
            let shader = match gl.create_shader(source.kind) {
                Ok(shader) => shader,
                Err(error) => {
                    cleanup(gl, program, &shaders);
                    bail!(
                        "{program_name}: could not create {} shader: {error}",
                        source.stage
                    );
                }
            };
            gl.shader_source(shader, source.source);
            gl.compile_shader(shader);
            if !gl.get_shader_compile_status(shader) {
                let log = gl.get_shader_info_log(shader);
                gl.delete_shader(shader);
                cleanup(gl, program, &shaders);
                bail!(
                    "{program_name}: {} shader `{}` failed:\n{}\n--- numbered source ---\n{}",
                    source.stage,
                    source.path,
                    log,
                    numbered_source(source.source)
                );
            }
            gl.attach_shader(program, shader);
            shaders.push(shader);
        }
        gl.link_program(program);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            cleanup(gl, program, &shaders);
            let paths = sources
                .iter()
                .map(|source| format!("{} `{}`", source.stage, source.path))
                .collect::<Vec<_>>()
                .join(", ");
            bail!("{program_name}: link failed for {paths}:\n{log}");
        }
        for shader in shaders {
            gl.detach_shader(program, shader);
            gl.delete_shader(shader);
        }
        Ok(program)
    }
}

unsafe fn cleanup(gl: &glow::Context, program: glow::Program, shaders: &[glow::Shader]) {
    unsafe {
        for &shader in shaders {
            gl.detach_shader(program, shader);
            gl.delete_shader(shader);
        }
        gl.delete_program(program);
    }
}

fn numbered_source(source: &str) -> String {
    source
        .lines()
        .enumerate()
        .map(|(index, line)| format!("{:>4} | {line}", index + 1))
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_lines_are_one_based_and_aligned() {
        assert_eq!(numbered_source("alpha\nbeta"), "   1 | alpha\n   2 | beta");
    }

    #[test]
    fn shader_source_retains_diagnostic_identity() {
        let source = ShaderSource::new(7, "vertex", "shaders/example.vert", "source");
        assert_eq!(source.stage, "vertex");
        assert_eq!(source.path, "shaders/example.vert");
    }

    #[test]
    fn variant_defines_follow_the_version_directive() {
        assert_eq!(
            with_defines(
                "#version 330 core\nvoid main() {}\n",
                &["#define BOX_ONLY", "#define INTERVAL_INDEX"],
            ),
            "#version 330 core\n#define BOX_ONLY\n#define INTERVAL_INDEX\nvoid main() {}\n"
        );
        assert_eq!(with_defines("source", &[]), "source");
    }
}
