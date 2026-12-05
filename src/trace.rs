//! Shape tracing: an outline stands upright in front of the arm, facing it, and
//! the player runs the tool point along it. Each stretch of the outline counts
//! as traced once the tool point passes within `TOLERANCE` of it, in any order;
//! the clock starts at the first stretch traced and stops when the last is.

use glam::{Vec2, Vec3};

pub const SHAPES: [&str; 3] = ["Square", "Triangle", "Circle"];

/// Centre of every outline: in front of the arm, about the height the rest
/// pose holds the gripper at. The outline lies in the plane x = CENTER.x.
const CENTER: Vec3 = Vec3::new(0.28, 0.25, 0.0);
/// Square side; the circle's diameter; the triangle fits the same circle.
const SIZE: f32 = 0.16;
/// Spacing of the points the outline is checked at (m).
const SPACING: f32 = 0.005;
/// The tool point this close to a point of the outline traces it.
pub const TOLERANCE: f32 = 0.015;

pub struct Trace {
    shape: usize,
    points: Vec<Vec3>,
    done: Vec<bool>,
    elapsed: f32,
}

/// Corners of a closed outline, in the plane's (sideways, up) coordinates.
fn corners(shape: usize) -> Vec<Vec2> {
    let r = SIZE / 2.0;
    let around = |n: usize, start: f32| -> Vec<Vec2> {
        (0..n)
            .map(|i| {
                let a = start + i as f32 * std::f32::consts::TAU / n as f32;
                Vec2::new(a.cos(), a.sin()) * r
            })
            .collect()
    };
    match shape {
        0 => vec![Vec2::new(-r, -r), Vec2::new(r, -r), Vec2::new(r, r), Vec2::new(-r, r)],
        1 => around(3, std::f32::consts::FRAC_PI_2),
        _ => around(96, 0.0),
    }
}

/// Points every `SPACING` (or a little less) along the closed outline.
fn outline(shape: usize) -> Vec<Vec3> {
    let c = corners(shape);
    let mut points = Vec::new();
    for (i, &a) in c.iter().enumerate() {
        let b = c[(i + 1) % c.len()];
        let n = ((b - a).length() / SPACING).ceil().max(1.0) as usize;
        for k in 0..n {
            let p = a.lerp(b, k as f32 / n as f32);
            // sideways is world −Z (to the arm's left as it faces +X), up is +Y
            points.push(Vec3::new(CENTER.x, CENTER.y + p.y, CENTER.z - p.x));
        }
    }
    points
}

impl Trace {
    pub fn new(shape: usize) -> Self {
        let shape = shape % SHAPES.len();
        let points = outline(shape);
        let done = vec![false; points.len()];
        Self { shape, points, done, elapsed: 0.0 }
    }

    /// The same shape, untraced.
    pub fn restart(&mut self) {
        *self = Self::new(self.shape);
    }

    /// The next shape, untraced.
    pub fn next(&mut self) {
        *self = Self::new(self.shape + 1);
    }

    pub fn shape(&self) -> usize {
        self.shape
    }

    pub fn points(&self) -> &[Vec3] {
        &self.points
    }

    pub fn traced(&self, i: usize) -> bool {
        self.done[i]
    }

    /// Share of the outline traced, 0..1.
    pub fn progress(&self) -> f32 {
        self.done.iter().filter(|&&d| d).count() as f32 / self.done.len() as f32
    }

    pub fn finished(&self) -> bool {
        self.done.iter().all(|&d| d)
    }

    /// Seconds since the first stretch was traced (stopped once finished).
    pub fn elapsed(&self) -> f32 {
        self.elapsed
    }

    pub fn step(&mut self, tip: Vec3, dt: f32) {
        if self.finished() {
            return;
        }
        if self.done.iter().any(|&d| d) {
            self.elapsed += dt;
        }
        for (p, d) in self.points.iter().zip(self.done.iter_mut()) {
            if p.distance(tip) < TOLERANCE {
                *d = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arm::{deg, Arm, JOINTS, TILT_MAX, TILT_MIN};

    #[test]
    fn tracing_the_whole_outline_finishes_and_stops_the_clock() {
        for shape in 0..SHAPES.len() {
            let mut t = Trace::new(shape);
            // waiting near it doesn't start the clock
            t.step(CENTER, 1.0);
            assert_eq!(t.elapsed(), 0.0);
            assert_eq!(t.progress(), 0.0);
            let path = t.points().to_vec();
            for p in &path {
                t.step(*p + Vec3::new(0.005, 0.0, 0.0), 0.05);
            }
            assert!(t.finished(), "{} at {}", SHAPES[shape], t.progress());
            let time = t.elapsed();
            assert!(time > 0.0);
            t.step(path[0], 1.0);
            assert_eq!(t.elapsed(), time, "the clock stops when it's done");
        }
    }

    #[test]
    fn passing_wide_of_the_outline_traces_nothing() {
        let mut t = Trace::new(0);
        for p in t.points().to_vec() {
            // in front of the outline, off its plane
            t.step(p - Vec3::X * (TOLERANCE + 0.005), 0.05);
        }
        assert_eq!(t.progress(), 0.0);
    }

    #[test]
    fn next_cycles_the_shapes_and_clears_the_progress() {
        let mut t = Trace::new(0);
        let p = t.points()[0];
        t.step(p, 0.1);
        assert!(t.progress() > 0.0);
        t.next();
        assert_eq!((t.shape(), t.progress(), t.elapsed()), (1, 0.0, 0.0));
        t.next();
        t.next();
        assert_eq!(t.shape(), 0);
    }

    /// Every point of every outline is somewhere the arm can put its tool point,
    /// within the joint and tilt limits.
    #[test]
    fn every_outline_is_within_reach() {
        // the arm's vertical plane: (outward, up) of the tool for each shoulder and elbow
        let mut reachable = Vec::new();
        let mut arm = Arm::new();
        let step = deg(0.5);
        let mut q1 = JOINTS[1].min;
        while q1 <= JOINTS[1].max {
            let mut q2 = JOINTS[2].min;
            while q2 <= JOINTS[2].max {
                if (TILT_MIN..=TILT_MAX).contains(&(q1 + q2)) {
                    arm.set_angles([0.0, q1, q2, 0.0]);
                    reachable.push(arm.planar_tool().0);
                }
                q2 += step;
            }
            q1 += step;
        }
        for shape in 0..SHAPES.len() {
            for p in Trace::new(shape).points() {
                let target = Vec2::new(Vec2::new(p.x, p.z).length(), p.y);
                let miss = reachable.iter().map(|r| r.distance(target)).fold(f32::MAX, f32::min);
                assert!(miss < 0.004, "{} point {p} is {miss} m out of reach", SHAPES[shape]);
            }
        }
    }
}
