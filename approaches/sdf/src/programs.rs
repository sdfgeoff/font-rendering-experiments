use anyhow::Result;

pub(crate) unsafe fn create_msdf_program(gl: &glow::Context) -> Result<glow::Program> {
    unsafe {
        create(
            gl,
            "multi-channel SDF",
            "msdf.frag",
            include_str!("../shaders/msdf.frag"),
        )
    }
}

pub(crate) unsafe fn create_displacement_program(gl: &glow::Context) -> Result<glow::Program> {
    unsafe {
        create(
            gl,
            "signed displacement field",
            "displacement.frag",
            include_str!("../shaders/displacement.frag"),
        )
    }
}

pub(crate) unsafe fn create_unit_normal_program(gl: &glow::Context) -> Result<glow::Program> {
    unsafe {
        create(
            gl,
            "unit-normal SDF",
            "unit-normal.frag",
            include_str!("../shaders/unit-normal.frag"),
        )
    }
}

pub(crate) unsafe fn create_gradient_program(gl: &glow::Context) -> Result<glow::Program> {
    unsafe {
        create(
            gl,
            "gradient SDF",
            "gradient.frag",
            include_str!("../shaders/gradient.frag"),
        )
    }
}

pub(crate) unsafe fn create_covariant_program(gl: &glow::Context) -> Result<glow::Program> {
    unsafe {
        create(
            gl,
            "covariant SDF",
            "covariant.frag",
            include_str!("../shaders/covariant.frag"),
        )
    }
}

pub(crate) unsafe fn create_curvature_program(gl: &glow::Context) -> Result<glow::Program> {
    unsafe {
        create(
            gl,
            "curvature SDF",
            "curvature.frag",
            include_str!("../shaders/curvature.frag"),
        )
    }
}

pub(crate) unsafe fn create_program(gl: &glow::Context) -> Result<glow::Program> {
    unsafe {
        create(
            gl,
            "scalar SDF",
            "scalar.frag",
            include_str!("../shaders/scalar.frag"),
        )
    }
}

pub(crate) unsafe fn create_combined_sat_program(gl: &glow::Context) -> Result<glow::Program> {
    unsafe {
        create(
            gl,
            "combined SDF/SAT",
            "combined-sat.frag",
            include_str!("../shaders/combined-sat.frag"),
        )
    }
}

pub(crate) unsafe fn create_packed_sat_program(gl: &glow::Context) -> Result<glow::Program> {
    unsafe {
        create(
            gl,
            "packed SDF/SAT",
            "packed-sat.frag",
            include_str!("../shaders/packed-sat.frag"),
        )
    }
}

pub(crate) unsafe fn create_cubic_program(gl: &glow::Context) -> Result<glow::Program> {
    unsafe {
        create(
            gl,
            "cubic SDF",
            "cubic.frag",
            include_str!("../shaders/cubic.frag"),
        )
    }
}

unsafe fn create(
    gl: &glow::Context,
    name: &str,
    fragment_name: &str,
    fragment: &str,
) -> Result<glow::Program> {
    let fragment_path = format!("approaches/sdf/shaders/{fragment_name}");
    unsafe {
        gl_shader::create_program(
            gl,
            name,
            &[
                gl_shader::ShaderSource::new(
                    glow::VERTEX_SHADER,
                    "vertex",
                    "approaches/sdf/shaders/scene.vert",
                    include_str!("../shaders/scene.vert"),
                ),
                gl_shader::ShaderSource::new(
                    glow::FRAGMENT_SHADER,
                    "fragment",
                    &fragment_path,
                    fragment,
                ),
            ],
        )
    }
}
