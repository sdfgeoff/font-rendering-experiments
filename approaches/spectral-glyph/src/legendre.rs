use analytic_outline::Segment;

pub(super) const DEGREE: usize = 17;
pub(super) const COEFFICIENT_COUNT: usize = (DEGREE + 1) * (DEGREE + 2) / 2;
pub(super) const PACKED_TEXELS: usize = 50;

// A 19-point Gauss-Legendre rule exactly integrates polynomials through degree
// 37. Green's-theorem integrands for total-degree-17 moments of a quadratic
// segment have degree at most 2 * (17 + 1) + 1 = 37.
const GAUSS_NODES: [f64; 19] = [
    -0.992_406_843_843_584_4,
    -0.960_208_152_134_83,
    -0.903_155_903_614_817_9,
    -0.822_714_656_537_142_8,
    -0.720_966_177_335_229_4,
    -0.600_545_304_661_681,
    -0.464_570_741_375_960_94,
    -0.316_564_099_963_629_83,
    -0.160_358_645_640_225_38,
    0.0,
    0.160_358_645_640_225_38,
    0.316_564_099_963_629_83,
    0.464_570_741_375_960_94,
    0.600_545_304_661_681,
    0.720_966_177_335_229_4,
    0.822_714_656_537_142_8,
    0.903_155_903_614_817_9,
    0.960_208_152_134_83,
    0.992_406_843_843_584_4,
];

const GAUSS_WEIGHTS: [f64; 19] = [
    0.019_461_788_229_726_478,
    0.044_814_226_765_699_6,
    0.069_044_542_737_641_23,
    0.091_490_021_622_449_99,
    0.111_566_645_547_333_99,
    0.128_753_962_539_336_21,
    0.142_606_702_173_606_6,
    0.152_766_042_065_859_67,
    0.158_968_843_393_954_34,
    0.161_054_449_848_783_7,
    0.158_968_843_393_954_34,
    0.152_766_042_065_859_67,
    0.142_606_702_173_606_6,
    0.128_753_962_539_336_21,
    0.111_566_645_547_333_99,
    0.091_490_021_622_449_99,
    0.069_044_542_737_641_23,
    0.044_814_226_765_699_6,
    0.019_461_788_229_726_478,
];

// Lines produce degree-18 integrands, so a 10-point rule is sufficient.
const LINE_GAUSS_NODES: [f64; 10] = [
    -0.973_906_528_517_171_7,
    -0.865_063_366_688_984_5,
    -0.679_409_568_299_024_4,
    -0.433_395_394_129_247_2,
    -0.148_874_338_981_631_22,
    0.148_874_338_981_631_22,
    0.433_395_394_129_247_2,
    0.679_409_568_299_024_4,
    0.865_063_366_688_984_5,
    0.973_906_528_517_171_7,
];

const LINE_GAUSS_WEIGHTS: [f64; 10] = [
    0.066_671_344_308_688_14,
    0.149_451_349_150_580_6,
    0.219_086_362_515_982_04,
    0.269_266_719_309_996_35,
    0.295_524_224_714_752_87,
    0.295_524_224_714_752_87,
    0.269_266_719_309_996_35,
    0.219_086_362_515_982_04,
    0.149_451_349_150_580_6,
    0.066_671_344_308_688_14,
];

#[derive(Clone, Copy, Default)]
struct CompensatedSum {
    sum: f64,
    correction: f64,
}

impl CompensatedSum {
    fn add(&mut self, value: f64) {
        let next = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.correction += (self.sum - next) + value;
        } else {
            self.correction += (value - next) + self.sum;
        }
        self.sum = next;
    }

    fn total(self) -> f64 {
        self.sum + self.correction
    }
}

fn row_start(degree_y: usize) -> usize {
    degree_y * (DEGREE + 1) - degree_y * degree_y.saturating_sub(1) / 2
}

fn moment_index(degree_x: usize, degree_y: usize) -> usize {
    debug_assert!(degree_x + degree_y <= DEGREE);
    row_start(degree_y) + degree_x
}

fn normalized_segment(segment: Segment, rect: [f64; 4]) -> [[f64; 2]; 3] {
    let width = rect[2] - rect[0];
    let height = rect[3] - rect[1];
    let normalize = |point: [f32; 2]| {
        [
            (f64::from(point[0]) - rect[0]) / width,
            (f64::from(point[1]) - rect[1]) / height,
        ]
    };
    [
        normalize(segment.p0()),
        normalize(segment.control()),
        normalize(segment.p2()),
    ]
}

fn point_and_dy(segment: Segment, points: [[f64; 2]; 3], t: f64) -> ([f64; 2], f64) {
    if !segment.is_quadratic() {
        return (
            [
                points[0][0] + (points[2][0] - points[0][0]) * t,
                points[0][1] + (points[2][1] - points[0][1]) * t,
            ],
            points[2][1] - points[0][1],
        );
    }
    let u = 1.0 - t;
    (
        [
            u * u * points[0][0] + 2.0 * u * t * points[1][0] + t * t * points[2][0],
            u * u * points[0][1] + 2.0 * u * t * points[1][1] + t * t * points[2][1],
        ],
        2.0 * (u * (points[1][1] - points[0][1]) + t * (points[2][1] - points[1][1])),
    )
}

/// Signed normalized Cartesian moments ordered by y degree, then x degree.
///
/// Green's theorem gives
/// `integral_D x^i y^j dA = integral_boundary x^(i+1) y^j dy / (i+1)`.
pub(super) fn outline_moments(segments: &[Segment], rect: [f64; 4]) -> Vec<f64> {
    assert!(rect[2] > rect[0] && rect[3] > rect[1]);
    let mut sums = vec![CompensatedSum::default(); COEFFICIENT_COUNT];
    for &segment in segments {
        let points = normalized_segment(segment, rect);
        let horizontal = if segment.is_quadratic() {
            points[0][1] == points[1][1] && points[1][1] == points[2][1]
        } else {
            points[0][1] == points[2][1]
        };
        if horizontal {
            continue;
        }
        let segment_moments = if segment.is_quadratic() {
            integrate_segment(segment, points, &GAUSS_NODES, &GAUSS_WEIGHTS)
        } else {
            integrate_segment(segment, points, &LINE_GAUSS_NODES, &LINE_GAUSS_WEIGHTS)
        };
        for (sum, moment) in sums.iter_mut().zip(segment_moments) {
            sum.add(moment);
        }
    }
    sums.into_iter().map(CompensatedSum::total).collect()
}

fn integrate_segment<const N: usize>(
    segment: Segment,
    points: [[f64; 2]; 3],
    nodes: &[f64; N],
    weights: &[f64; N],
) -> [f64; COEFFICIENT_COUNT] {
    let mut moments = [0.0_f64; COEFFICIENT_COUNT];
    for (&node, &weight) in nodes.iter().zip(weights) {
        let t = 0.5 * (node + 1.0);
        let weight = 0.5 * weight;
        let (point, dy) = point_and_dy(segment, points, t);
        let mut x_powers = [1.0; DEGREE + 2];
        let mut y_powers = [1.0; DEGREE + 1];
        for degree in 1..x_powers.len() {
            x_powers[degree] = x_powers[degree - 1] * point[0];
        }
        for degree in 1..y_powers.len() {
            y_powers[degree] = y_powers[degree - 1] * point[1];
        }
        for (degree_y, &y_power) in y_powers.iter().enumerate() {
            for degree_x in 0..=DEGREE - degree_y {
                moments[moment_index(degree_x, degree_y)] +=
                    weight * x_powers[degree_x + 1] * y_power * dy / (degree_x + 1) as f64;
            }
        }
    }
    moments
}

fn shifted_legendre_polynomials() -> [[f64; DEGREE + 1]; DEGREE + 1] {
    let mut polynomials = [[0.0; DEGREE + 1]; DEGREE + 1];
    polynomials[0][0] = 1.0;
    polynomials[1][0] = -1.0;
    polynomials[1][1] = 2.0;
    for degree in 1..DEGREE {
        let forward = (2 * degree + 1) as f64 / (degree + 1) as f64;
        let previous = degree as f64 / (degree + 1) as f64;
        for power in 0..=degree {
            polynomials[degree + 1][power] -= forward * polynomials[degree][power];
            polynomials[degree + 1][power + 1] += 2.0 * forward * polynomials[degree][power];
        }
        let previous_polynomial = polynomials[degree - 1];
        for (coefficient, previous_coefficient) in polynomials[degree + 1]
            .iter_mut()
            .zip(previous_polynomial)
            .take(degree)
        {
            *coefficient -= previous * previous_coefficient;
        }
    }
    polynomials
}

/// Projects a non-zero-winding outline directly into the triangular shifted
/// Legendre basis consumed by the existing shader.
pub(super) fn build_coefficients(segments: &[Segment], rect: [f64; 4]) -> Vec<[f32; 2]> {
    let moments = outline_moments(segments, rect);
    let orientation = moments[0].signum();
    if orientation == 0.0 {
        return vec![[0.0; 2]; COEFFICIENT_COUNT];
    }
    let polynomials = shifted_legendre_polynomials();
    let mut coefficients = vec![[0.0_f32; 2]; COEFFICIENT_COUNT];
    for degree_y in 0..=DEGREE {
        for degree_x in 0..=DEGREE - degree_y {
            let mut projection = CompensatedSum::default();
            for power_y in 0..=degree_y {
                for power_x in 0..=degree_x {
                    projection.add(
                        polynomials[degree_x][power_x]
                            * polynomials[degree_y][power_y]
                            * moments[moment_index(power_x, power_y)],
                    );
                }
            }
            coefficients[moment_index(degree_x, degree_y)][0] = (orientation
                * projection.total()
                * (2 * degree_x + 1) as f64
                * (2 * degree_y + 1) as f64)
                as f32;
        }
    }
    coefficients
}

#[cfg(test)]
mod tests {
    use super::*;
    use analytic_outline::GlyphArea;

    const GRID: usize = 48;

    fn unit_square() -> Vec<Segment> {
        vec![
            Segment::line([0.0, 0.0], [1.0, 0.0]),
            Segment::line([1.0, 0.0], [1.0, 1.0]),
            Segment::line([1.0, 1.0], [0.0, 1.0]),
            Segment::line([0.0, 1.0], [0.0, 0.0]),
        ]
    }

    #[test]
    fn gauss_rule_integrates_every_required_monomial() {
        for degree in 0..=2 * (DEGREE + 1) + 1 {
            let actual = GAUSS_NODES
                .iter()
                .zip(GAUSS_WEIGHTS)
                .map(|(&node, weight)| {
                    let t = 0.5 * (node + 1.0);
                    0.5 * weight * t.powi(degree as i32)
                })
                .sum::<f64>();
            let expected = 1.0 / (degree + 1) as f64;
            assert!(
                (actual - expected).abs() < 2.0e-15,
                "degree {degree}: {actual} != {expected}"
            );
        }
    }

    #[test]
    fn line_gauss_rule_integrates_every_required_monomial() {
        for degree in 0..=DEGREE + 1 {
            let actual = LINE_GAUSS_NODES
                .iter()
                .zip(LINE_GAUSS_WEIGHTS)
                .map(|(&node, weight)| {
                    let t = 0.5 * (node + 1.0);
                    0.5 * weight * t.powi(degree as i32)
                })
                .sum::<f64>();
            let expected = 1.0 / (degree + 1) as f64;
            assert!(
                (actual - expected).abs() < 2.0e-15,
                "degree {degree}: {actual} != {expected}"
            );
        }
    }

    fn reversed(segment: Segment) -> Segment {
        if segment.is_quadratic() {
            Segment::quadratic(segment.p2(), segment.control(), segment.p0())
        } else {
            Segment::line(segment.p2(), segment.p0())
        }
    }

    fn shifted_legendre_values(x: f64) -> [f64; DEGREE + 2] {
        let mut values = [0.0; DEGREE + 2];
        let t = 2.0 * x - 1.0;
        values[0] = 1.0;
        values[1] = t;
        for degree in 1..=DEGREE {
            values[degree + 1] = ((2 * degree + 1) as f64 * t * values[degree]
                - degree as f64 * values[degree - 1])
                / (degree + 1) as f64;
        }
        values
    }

    fn shifted_legendre_integrals(lo: f64, hi: f64) -> [f64; DEGREE + 1] {
        let at_lo = shifted_legendre_values(lo);
        let at_hi = shifted_legendre_values(hi);
        let mut integrals = [0.0; DEGREE + 1];
        integrals[0] = hi - lo;
        for degree in 1..=DEGREE {
            integrals[degree] = (at_hi[degree + 1] - at_hi[degree - 1] - at_lo[degree + 1]
                + at_lo[degree - 1])
                / (2 * (2 * degree + 1)) as f64;
        }
        integrals
    }

    fn grid_coefficients(segments: &[Segment], rect: [f64; 4]) -> Vec<[f32; 2]> {
        let area = GlyphArea::from_segments(segments);
        let width = rect[2] - rect[0];
        let height = rect[3] - rect[1];
        let cell_area = width * height / (GRID * GRID) as f64;
        let mut coverage = vec![0.0; GRID * GRID];
        for y in 0..GRID {
            for x in 0..GRID {
                let bounds = [
                    rect[0] + width * x as f64 / GRID as f64,
                    rect[1] + height * y as f64 / GRID as f64,
                    rect[0] + width * (x + 1) as f64 / GRID as f64,
                    rect[1] + height * (y + 1) as f64 / GRID as f64,
                ];
                coverage[y * GRID + x] = area.covered_area(bounds) / cell_area;
            }
        }
        let cell_integrals: Vec<_> = (0..GRID)
            .map(|cell| {
                shifted_legendre_integrals(
                    cell as f64 / GRID as f64,
                    (cell + 1) as f64 / GRID as f64,
                )
            })
            .collect();
        let mut coefficients = vec![[0.0_f32; 2]; COEFFICIENT_COUNT];
        for degree_y in 0..=DEGREE {
            for degree_x in 0..=DEGREE - degree_y {
                let projection = (0..GRID)
                    .flat_map(|y| (0..GRID).map(move |x| (x, y)))
                    .map(|(x, y)| {
                        coverage[y * GRID + x]
                            * cell_integrals[x][degree_x]
                            * cell_integrals[y][degree_y]
                    })
                    .sum::<f64>();
                coefficients[moment_index(degree_x, degree_y)][0] =
                    (projection * (2 * degree_x + 1) as f64 * (2 * degree_y + 1) as f64) as f32;
            }
        }
        coefficients
    }

    #[test]
    fn unit_square_matches_closed_form_moments() {
        let moments = outline_moments(&unit_square(), [0.0, 0.0, 1.0, 1.0]);
        for degree_y in 0..=DEGREE {
            for degree_x in 0..=DEGREE - degree_y {
                let expected = 1.0 / ((degree_x + 1) * (degree_y + 1)) as f64;
                let actual = moments[moment_index(degree_x, degree_y)];
                assert!(
                    (actual - expected).abs() < 1.0e-11,
                    "({degree_x}, {degree_y}): {actual} != {expected}"
                );
            }
        }
    }

    #[test]
    fn reversing_a_contour_negates_every_moment() {
        let forward = unit_square();
        let reverse: Vec<_> = forward.into_iter().rev().map(reversed).collect();
        let forward = outline_moments(&unit_square(), [0.0, 0.0, 1.0, 1.0]);
        let reverse = outline_moments(&reverse, [0.0, 0.0, 1.0, 1.0]);
        assert!(
            forward
                .iter()
                .zip(reverse)
                .all(|(a, b)| (a + b).abs() < 1.0e-11)
        );
    }

    #[test]
    fn quadratic_contour_matches_independent_midpoint_integration() {
        let segments = [
            Segment::quadratic([0.0, 0.0], [0.5, 1.0], [1.0, 0.0]),
            Segment::line([1.0, 0.0], [0.0, 0.0]),
        ];
        let moments = outline_moments(&segments, [0.0, 0.0, 1.0, 1.0]);
        let orientation = moments[0].signum();
        let samples = 200_000;
        for (degree_x, degree_y) in [(0, 0), (1, 0), (0, 1), (4, 3), (9, 7)] {
            let expected = (0..samples)
                .map(|sample| {
                    let x = (sample as f64 + 0.5) / samples as f64;
                    let height = 2.0 * x * (1.0 - x);
                    x.powi(degree_x as i32) * height.powi(degree_y as i32 + 1)
                        / (degree_y + 1) as f64
                        / samples as f64
                })
                .sum::<f64>();
            let actual = orientation * moments[moment_index(degree_x, degree_y)];
            assert!(
                (actual - expected).abs() < 2.0e-10,
                "({degree_x}, {degree_y}): {actual} != {expected}"
            );
        }
    }

    #[test]
    fn direct_coefficients_preserve_constant_occupancy() {
        let coefficients = build_coefficients(&unit_square(), [0.0, 0.0, 1.0, 1.0]);
        assert!((coefficients[0][0] - 1.0).abs() < 1.0e-6);
        assert!(
            coefficients[1..]
                .iter()
                .all(|value| value[0].abs() < 1.0e-3)
        );
    }

    #[test]
    fn aligned_rectangle_matches_grid_projection_within_half_float_noise() {
        let segments = [
            Segment::line([0.25, 0.25], [0.75, 0.25]),
            Segment::line([0.75, 0.25], [0.75, 0.75]),
            Segment::line([0.75, 0.75], [0.25, 0.75]),
            Segment::line([0.25, 0.75], [0.25, 0.25]),
        ];
        let direct = build_coefficients(&segments, [0.0, 0.0, 1.0, 1.0]);
        let grid = grid_coefficients(&segments, [0.0, 0.0, 1.0, 1.0]);
        for (index, (direct, grid)) in direct.iter().zip(grid).enumerate() {
            assert!(
                (direct[0] - grid[0]).abs() < 2.0e-3,
                "coefficient {index}: {} != {}",
                direct[0],
                grid[0]
            );
        }
    }
}
