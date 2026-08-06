//! Exact axis-aligned area queries over scanline-monotone outline strips.

use std::collections::HashMap;

use crate::{OutlineStore, Segment};

#[derive(Clone, Copy, Debug)]
struct MonotoneSegment {
    segment: Segment,
    y_min: f64,
    y_max: f64,
    winding: i32,
}

/// A non-overlapping interior span bounded by two original outline curves.
#[derive(Clone, Copy, Debug)]
pub struct AreaStrip {
    pub left: Segment,
    pub right: Segment,
    pub y_min: f64,
    pub y_max: f64,
    pub x_min: f64,
    pub x_max: f64,
}

/// A glyph interior represented as disjoint, vertically monotone curve strips.
#[derive(Clone, Debug)]
pub struct GlyphArea {
    strips: Vec<AreaStrip>,
}

/// Exact zeroth and first moments of covered glyph area.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AreaMoments {
    pub area: f64,
    pub x: f64,
    pub y: f64,
    pub xx: f64,
    pub yy: f64,
    pub xy: f64,
    pub xxx: f64,
    pub yyy: f64,
    pub xxy: f64,
    pub xyy: f64,
}

impl std::ops::AddAssign for AreaMoments {
    fn add_assign(&mut self, rhs: Self) {
        self.area += rhs.area;
        self.x += rhs.x;
        self.y += rhs.y;
        self.xx += rhs.xx;
        self.yy += rhs.yy;
        self.xy += rhs.xy;
        self.xxx += rhs.xxx;
        self.yyy += rhs.yyy;
        self.xxy += rhs.xxy;
        self.xyy += rhs.xyy;
    }
}

impl std::ops::Sub for AreaMoments {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self {
            area: self.area - rhs.area,
            x: self.x - rhs.x,
            y: self.y - rhs.y,
            xx: self.xx - rhs.xx,
            yy: self.yy - rhs.yy,
            xy: self.xy - rhs.xy,
            xxx: self.xxx - rhs.xxx,
            yyy: self.yyy - rhs.yyy,
            xxy: self.xxy - rhs.xxy,
            xyy: self.xyy - rhs.xyy,
        }
    }
}

impl GlyphArea {
    pub fn from_store(store: &OutlineStore, glyph_id: u16) -> Self {
        let Some(glyph) = store.glyphs.get(&glyph_id) else {
            return Self { strips: Vec::new() };
        };
        Self::from_segments(
            &store.segments[glyph.segment_start..glyph.segment_start + glyph.segment_count],
        )
    }

    pub fn from_segments(segments: &[Segment]) -> Self {
        Self {
            strips: build_strips(segments),
        }
    }

    pub fn strips(&self) -> &[AreaStrip] {
        &self.strips
    }

    /// Returns the exact covered area inside `[x_min, y_min, x_max, y_max]`.
    pub fn covered_area(&self, rect: [f64; 4]) -> f64 {
        self.covered_moments(rect).area
    }

    /// Returns exact area and first moments inside
    /// `[x_min, y_min, x_max, y_max]`.
    pub fn covered_moments(&self, rect: [f64; 4]) -> AreaMoments {
        self.covered_moments_impl(rect, 1)
    }

    fn covered_moments_impl(&self, rect: [f64; 4], order: u8) -> AreaMoments {
        if rect[0] >= rect[2] || rect[1] >= rect[3] {
            return AreaMoments::default();
        }
        let mut result = self
            .strips
            .iter()
            .filter_map(|strip| {
                let y0 = rect[1].max(strip.y_min);
                let y1 = rect[3].min(strip.y_max);
                (y0 < y1 && rect[2] > strip.x_min && rect[0] < strip.x_max)
                    .then(|| strip_moments(*strip, y0, y1, rect[0], rect[2], order))
            })
            .fold(AreaMoments::default(), |mut total, value| {
                total += value;
                total
            });
        let maximum = (rect[2] - rect[0]) * (rect[3] - rect[1]);
        result.area = result.area.clamp(0.0, maximum);
        result
    }

    /// Returns area, first moments, and the exact symmetric second-moment tensor.
    pub fn covered_second_moments(&self, rect: [f64; 4]) -> AreaMoments {
        self.covered_moments_impl(rect, 2)
    }

    /// Returns all exact Cartesian area moments through total degree three.
    pub fn covered_third_moments(&self, rect: [f64; 4]) -> AreaMoments {
        self.covered_moments_impl(rect, 3)
    }
}

fn point(segment: Segment, t: f64) -> [f64; 2] {
    let p0 = segment.p0();
    let p1 = segment.control();
    let p2 = segment.p2();
    let p0 = [f64::from(p0[0]), f64::from(p0[1])];
    let p1 = [f64::from(p1[0]), f64::from(p1[1])];
    let p2 = [f64::from(p2[0]), f64::from(p2[1])];
    if !segment.is_quadratic() {
        return [p0[0] + (p2[0] - p0[0]) * t, p0[1] + (p2[1] - p0[1]) * t];
    }
    let u = 1.0 - t;
    [
        u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0],
        u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1],
    ]
}

fn split(segment: Segment, t: f64) -> (Segment, Segment) {
    let p0 = segment.p0();
    let p1 = segment.control();
    let p2 = segment.p2();
    let mix = |a: [f32; 2], b: [f32; 2]| {
        [
            (f64::from(a[0]) + (f64::from(b[0]) - f64::from(a[0])) * t) as f32,
            (f64::from(a[1]) + (f64::from(b[1]) - f64::from(a[1])) * t) as f32,
        ]
    };
    let a = mix(p0, p1);
    let b = mix(p1, p2);
    let middle = mix(a, b);
    (
        Segment::quadratic(p0, a, middle),
        Segment::quadratic(middle, b, p2),
    )
}

fn push_monotone(output: &mut Vec<MonotoneSegment>, segment: Segment) {
    let p0 = segment.p0();
    let p2 = segment.p2();
    let dy = f64::from(p2[1] - p0[1]);
    if dy.abs() <= 1.0e-8 {
        return;
    }
    output.push(MonotoneSegment {
        segment,
        y_min: f64::from(p0[1].min(p2[1])),
        y_max: f64::from(p0[1].max(p2[1])),
        winding: if dy > 0.0 { 1 } else { -1 },
    });
}

fn monotone_segments(segments: &[Segment]) -> Vec<MonotoneSegment> {
    let mut output = Vec::new();
    for &segment in segments {
        if !segment.is_quadratic() {
            push_monotone(&mut output, segment);
            continue;
        }
        let p0 = segment.p0();
        let p1 = segment.control();
        let p2 = segment.p2();
        let denominator = f64::from(p0[1] - 2.0 * p1[1] + p2[1]);
        let t = if denominator.abs() > 1.0e-12 {
            f64::from(p0[1] - p1[1]) / denominator
        } else {
            -1.0
        };
        if (1.0e-8..1.0 - 1.0e-8).contains(&t) {
            let (left, right) = split(segment, t);
            push_monotone(&mut output, left);
            push_monotone(&mut output, right);
        } else {
            push_monotone(&mut output, segment);
        }
    }
    output
}

fn curve_t_at_y(segment: Segment, y: f64) -> f64 {
    let p0 = segment.p0();
    let p1 = segment.control();
    let p2 = segment.p2();
    let a = f64::from(p0[1]);
    let b = f64::from(p1[1]);
    let c = f64::from(p2[1]);
    if !segment.is_quadratic() {
        return ((y - a) / (c - a)).clamp(0.0, 1.0);
    }
    let qa = a - 2.0 * b + c;
    let qb = 2.0 * (b - a);
    let qc = a - y;
    if qa.abs() < 1.0e-12 {
        return (-qc / qb).clamp(0.0, 1.0);
    }
    let root = (qb * qb - 4.0 * qa * qc).max(0.0).sqrt();
    let t0 = (-qb - root) / (2.0 * qa);
    let t1 = (-qb + root) / (2.0 * qa);
    if (-1.0e-8..=1.0 + 1.0e-8).contains(&t0) {
        t0.clamp(0.0, 1.0)
    } else {
        t1.clamp(0.0, 1.0)
    }
}

fn curve_x(segment: Segment, y: f64) -> f64 {
    point(segment, curve_t_at_y(segment, y))[0]
}

fn x_bounds(segment: Segment) -> [f64; 2] {
    let p0 = segment.p0();
    let p1 = segment.control();
    let p2 = segment.p2();
    [
        f64::from(p0[0].min(p1[0]).min(p2[0])),
        f64::from(p0[0].max(p1[0]).max(p2[0])),
    ]
}

fn segment_key(segment: Segment) -> [u32; 7] {
    let p0 = segment.p0();
    let p1 = segment.control();
    let p2 = segment.p2();
    [
        p0[0].to_bits(),
        p0[1].to_bits(),
        p1[0].to_bits(),
        p1[1].to_bits(),
        p2[0].to_bits(),
        p2[1].to_bits(),
        u32::from(segment.is_quadratic()),
    ]
}

fn build_strips(segments: &[Segment]) -> Vec<AreaStrip> {
    let segments = monotone_segments(segments);
    let mut levels: Vec<_> = segments
        .iter()
        .flat_map(|segment| [segment.y_min, segment.y_max])
        .collect();
    levels.sort_unstable_by(f64::total_cmp);
    levels.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-7);
    let mut strips: Vec<AreaStrip> = Vec::new();
    let mut latest: HashMap<([u32; 7], [u32; 7]), usize> = HashMap::new();
    for level in levels.windows(2) {
        let y_min = level[0];
        let y_max = level[1];
        if y_max - y_min <= 1.0e-8 {
            continue;
        }
        let y = 0.5 * (y_min + y_max);
        let mut crossings: Vec<_> = segments
            .iter()
            .filter(|segment| y >= segment.y_min && y < segment.y_max)
            .map(|segment| (curve_x(segment.segment, y), *segment))
            .collect();
        crossings.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut winding = 0;
        let mut left = None;
        for (_, boundary) in crossings {
            let before = winding;
            winding += boundary.winding;
            if before == 0 && winding != 0 {
                left = Some(boundary.segment);
            } else if before != 0 && winding == 0 {
                let Some(left) = left.take() else { continue };
                let left_bounds = x_bounds(left);
                let right_bounds = x_bounds(boundary.segment);
                let strip = AreaStrip {
                    left,
                    right: boundary.segment,
                    y_min,
                    y_max,
                    x_min: left_bounds[0].min(right_bounds[0]),
                    x_max: left_bounds[1].max(right_bounds[1]),
                };
                let key = (segment_key(strip.left), segment_key(strip.right));
                if let Some(&index) = latest.get(&key)
                    && (strips[index].y_max - y_min).abs() <= 1.0e-7
                {
                    strips[index].y_max = y_max;
                    strips[index].x_min = strips[index].x_min.min(strip.x_min);
                    strips[index].x_max = strips[index].x_max.max(strip.x_max);
                } else {
                    latest.insert(key, strips.len());
                    strips.push(strip);
                }
            }
        }
    }
    strips
}

#[cfg(test)]
fn integral_x_dy_at(segment: Segment, t: f64) -> f64 {
    let p0 = segment.p0();
    let p1 = segment.control();
    let p2 = segment.p2();
    let p0 = [f64::from(p0[0]), f64::from(p0[1])];
    let p1 = [f64::from(p1[0]), f64::from(p1[1])];
    let p2 = [f64::from(p2[0]), f64::from(p2[1])];
    if !segment.is_quadratic() {
        let dx = p2[0] - p0[0];
        let dy = p2[1] - p0[1];
        return dy * (p0[0] * t + 0.5 * dx * t * t);
    }
    let ax = p0[0] - 2.0 * p1[0] + p2[0];
    let bx = 2.0 * (p1[0] - p0[0]);
    let ay = p0[1] - 2.0 * p1[1] + p2[1];
    let by = 2.0 * (p1[1] - p0[1]);
    let c0 = p0[0] * by;
    let c1 = 2.0 * p0[0] * ay + bx * by;
    let c2 = 2.0 * bx * ay + ax * by;
    let c3 = 2.0 * ax * ay;
    c0 * t + 0.5 * c1 * t * t + c2 / 3.0 * t.powi(3) + 0.25 * c3 * t.powi(4)
}

fn polynomial(segment: Segment) -> ([f64; 3], [f64; 3]) {
    let p0 = segment.p0();
    let p1 = segment.control();
    let p2 = segment.p2();
    let coordinate = |index: usize| {
        let p0 = f64::from(p0[index]);
        let p2 = f64::from(p2[index]);
        if segment.is_quadratic() {
            let p1 = f64::from(p1[index]);
            [p0, 2.0 * (p1 - p0), p0 - 2.0 * p1 + p2]
        } else {
            [p0, p2 - p0, 0.0]
        }
    };
    (coordinate(0), coordinate(1))
}

fn multiply(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut result = vec![0.0; a.len() + b.len() - 1];
    for (i, &left) in a.iter().enumerate() {
        for (j, &right) in b.iter().enumerate() {
            result[i + j] += left * right;
        }
    }
    result
}

fn integrate_polynomial(coefficients: &[f64], t: f64) -> f64 {
    coefficients
        .iter()
        .enumerate()
        .map(|(degree, coefficient)| coefficient * t.powi(degree as i32 + 1) / (degree + 1) as f64)
        .sum()
}

fn curve_moments_at(segment: Segment, t: f64, order: u8) -> AreaMoments {
    let (x, y) = polynomial(segment);
    let dy = [y[1], 2.0 * y[2]];
    let x_dy = multiply(&x, &dy);
    let x2_dy = multiply(&multiply(&x, &x), &dy);
    let yx_dy = multiply(&multiply(&y, &x), &dy);
    let (xx, yy, xy) = if order >= 2 {
        let x3_dy = multiply(&multiply(&multiply(&x, &x), &x), &dy);
        let y2x_dy = multiply(&multiply(&multiply(&y, &y), &x), &dy);
        let x2y_dy = multiply(&multiply(&multiply(&x, &x), &y), &dy);
        (
            integrate_polynomial(&x3_dy, t) / 3.0,
            integrate_polynomial(&y2x_dy, t),
            0.5 * integrate_polynomial(&x2y_dy, t),
        )
    } else {
        (0.0, 0.0, 0.0)
    };
    let (xxx, yyy, xxy, xyy) = if order >= 3 {
        let x2 = multiply(&x, &x);
        let x3 = multiply(&x2, &x);
        let x4_dy = multiply(&multiply(&x3, &x), &dy);
        let y3x_dy = multiply(&multiply(&multiply(&y, &y), &y), &x_dy);
        let x3y_dy = multiply(&multiply(&x3, &y), &dy);
        let x2y2_dy = multiply(&multiply(&x2, &multiply(&y, &y)), &dy);
        (
            0.25 * integrate_polynomial(&x4_dy, t),
            integrate_polynomial(&y3x_dy, t),
            integrate_polynomial(&x3y_dy, t) / 3.0,
            0.5 * integrate_polynomial(&x2y2_dy, t),
        )
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };
    AreaMoments {
        area: integrate_polynomial(&x_dy, t),
        x: 0.5 * integrate_polynomial(&x2_dy, t),
        y: integrate_polynomial(&yx_dy, t),
        xx,
        yy,
        xy,
        xxx,
        yyy,
        xxy,
        xyy,
    }
}

fn curve_moments(segment: Segment, y0: f64, y1: f64, order: u8) -> AreaMoments {
    curve_moments_at(segment, curve_t_at_y(segment, y1), order)
        - curve_moments_at(segment, curve_t_at_y(segment, y0), order)
}

fn add_x_roots(segment: Segment, edge: f64, y0: f64, y1: f64, cuts: &mut Vec<f64>) {
    let p0 = segment.p0();
    let p1 = segment.control();
    let p2 = segment.p2();
    let x0 = f64::from(p0[0]);
    let x1 = f64::from(p1[0]);
    let x2 = f64::from(p2[0]);
    let mut add = |t: f64| {
        if t > 0.0 && t < 1.0 {
            let y = point(segment, t)[1];
            if y > y0 + 1.0e-10 && y < y1 - 1.0e-10 {
                cuts.push(y);
            }
        }
    };
    if !segment.is_quadratic() {
        let denominator = x2 - x0;
        if denominator.abs() > 1.0e-12 {
            add((edge - x0) / denominator);
        }
        return;
    }
    let a = x0 - 2.0 * x1 + x2;
    let b = 2.0 * (x1 - x0);
    let c = x0 - edge;
    if a.abs() < 1.0e-12 {
        if b.abs() > 1.0e-12 {
            add(-c / b);
        }
        return;
    }
    let discriminant = b * b - 4.0 * a * c;
    if discriminant >= 0.0 {
        let root = discriminant.sqrt();
        add((-b - root) / (2.0 * a));
        add((-b + root) / (2.0 * a));
    }
}

fn constant_boundary_moments(x: f64, y0: f64, y1: f64, order: u8) -> AreaMoments {
    AreaMoments {
        area: x * (y1 - y0),
        x: 0.5 * x * x * (y1 - y0),
        y: 0.5 * x * (y1 * y1 - y0 * y0),
        xx: if order >= 2 {
            x.powi(3) * (y1 - y0) / 3.0
        } else {
            0.0
        },
        yy: if order >= 2 {
            x * (y1.powi(3) - y0.powi(3)) / 3.0
        } else {
            0.0
        },
        xy: if order >= 2 {
            0.25 * x * x * (y1 * y1 - y0 * y0)
        } else {
            0.0
        },
        xxx: if order >= 3 {
            0.25 * x.powi(4) * (y1 - y0)
        } else {
            0.0
        },
        yyy: if order >= 3 {
            0.25 * x * (y1.powi(4) - y0.powi(4))
        } else {
            0.0
        },
        xxy: if order >= 3 {
            x.powi(3) * (y1 * y1 - y0 * y0) / 6.0
        } else {
            0.0
        },
        xyy: if order >= 3 {
            x * x * (y1.powi(3) - y0.powi(3)) / 6.0
        } else {
            0.0
        },
    }
}

fn clamped_moments(segment: Segment, y0: f64, y1: f64, x0: f64, x1: f64, order: u8) -> AreaMoments {
    let x = curve_x(segment, 0.5 * (y0 + y1));
    if x <= x0 {
        constant_boundary_moments(x0, y0, y1, order)
    } else if x >= x1 {
        constant_boundary_moments(x1, y0, y1, order)
    } else {
        curve_moments(segment, y0, y1, order)
    }
}

fn strip_moments(strip: AreaStrip, y0: f64, y1: f64, x0: f64, x1: f64, order: u8) -> AreaMoments {
    let mut cuts = vec![y0, y1];
    for segment in [strip.left, strip.right] {
        add_x_roots(segment, x0, y0, y1, &mut cuts);
        add_x_roots(segment, x1, y0, y1, &mut cuts);
    }
    cuts.sort_unstable_by(f64::total_cmp);
    cuts.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-9);
    cuts.windows(2)
        .map(|interval| {
            let ya = interval[0];
            let yb = interval[1];
            let ym = 0.5 * (ya + yb);
            let (left, right) = if curve_x(strip.left, ym) <= curve_x(strip.right, ym) {
                (strip.left, strip.right)
            } else {
                (strip.right, strip.left)
            };
            let mut moments = clamped_moments(right, ya, yb, x0, x1, order)
                - clamped_moments(left, ya, yb, x0, x1, order);
            if moments.area < 0.0 {
                moments = AreaMoments::default();
            }
            moments
        })
        .fold(AreaMoments::default(), |mut total, value| {
            total += value;
            total
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangle_area_is_exact_under_clipping() {
        let area = GlyphArea::from_segments(&[
            Segment::line([0.0, 0.0], [10.0, 0.0]),
            Segment::line([10.0, 0.0], [10.0, 10.0]),
            Segment::line([10.0, 10.0], [0.0, 10.0]),
            Segment::line([0.0, 10.0], [0.0, 0.0]),
        ]);
        assert!((area.covered_area([0.0, 0.0, 10.0, 10.0]) - 100.0).abs() < 1.0e-9);
        assert!((area.covered_area([2.0, 1.0, 7.0, 6.0]) - 25.0).abs() < 1.0e-9);
        assert_eq!(area.covered_area([20.0, 20.0, 30.0, 30.0]), 0.0);

        let moments = area.covered_third_moments([2.0, 1.0, 7.0, 6.0]);
        assert!((moments.area - 25.0).abs() < 1.0e-9);
        assert!((moments.x - 25.0 * 4.5).abs() < 1.0e-9);
        assert!((moments.y - 25.0 * 3.5).abs() < 1.0e-9);
        assert!((moments.xx - 25.0 * 67.0 / 3.0).abs() < 1.0e-9);
        assert!((moments.yy - 25.0 * 43.0 / 3.0).abs() < 1.0e-9);
        assert!((moments.xy - 25.0 * 4.5 * 3.5).abs() < 1.0e-9);
        assert!((moments.xxx - 25.0 * 119.25).abs() < 1.0e-9);
        assert!((moments.yyy - 25.0 * 64.75).abs() < 1.0e-9);
        assert!((moments.xxy - 25.0 * (67.0 / 3.0) * 3.5).abs() < 1.0e-9);
        assert!((moments.xyy - 25.0 * 4.5 * (43.0 / 3.0)).abs() < 1.0e-9);
    }

    #[test]
    fn quadratic_arch_area_matches_green_theorem() {
        let area = GlyphArea::from_segments(&[
            Segment::quadratic([0.0, 0.0], [5.0, 10.0], [10.0, 0.0]),
            Segment::line([10.0, 0.0], [0.0, 0.0]),
        ]);
        assert!((area.covered_area([-1.0, -1.0, 11.0, 6.0]) - 100.0 / 3.0).abs() < 1.0e-6);
        let moments = area.covered_third_moments([-1.0, -1.0, 11.0, 6.0]);
        assert!((moments.x / moments.area - 5.0).abs() < 1.0e-6);
        assert!((moments.y - 200.0 / 3.0).abs() < 1.0e-6);
        assert!((moments.xx - 1000.0).abs() < 1.0e-6);
        assert!((moments.yy - 4000.0 / 21.0).abs() < 1.0e-6);
        assert!((moments.xy - 1000.0 / 3.0).abs() < 1.0e-6);
        assert!((moments.xxx - 20000.0 / 3.0).abs() < 1.0e-5);
        assert!((moments.yyy - 40000.0 / 63.0).abs() < 1.0e-5);
        assert!((moments.xxy - 40000.0 / 21.0).abs() < 1.0e-5);
        assert!((moments.xyy - 20000.0 / 21.0).abs() < 1.0e-5);
    }

    #[test]
    fn font_glyph_area_matches_independent_contour_integral() {
        let path = [
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        .into_iter()
        .find(|path| std::path::Path::new(path).is_file());
        let Some(path) = path else { return };
        let font = text_render_core::FontData::load(path, 0).unwrap();
        let glyph_id = font.face().glyph_index('O').unwrap().0;
        let store = OutlineStore::build(&font, [glyph_id]);
        let outline = store.glyphs[&glyph_id];
        let segments =
            &store.segments[outline.segment_start..outline.segment_start + outline.segment_count];
        let contour_area = segments
            .iter()
            .copied()
            .map(|segment| integral_x_dy_at(segment, 1.0))
            .sum::<f64>()
            .abs();
        let glyph = GlyphArea::from_store(&store, glyph_id);
        let bounds = outline.bounds;
        let strip_area = glyph.covered_area([
            f64::from(bounds[0]),
            f64::from(bounds[1]),
            f64::from(bounds[0] + bounds[2]),
            f64::from(bounds[1] + bounds[3]),
        ]);
        assert!((strip_area - contour_area).abs() < 1.0e-3);
    }
}
