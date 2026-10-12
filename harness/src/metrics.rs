//! Pure numeric helpers (mirrors src/jpt/metrics.py; unit-tested).

/// Energy (J) over [t0, t1] from power samples (W) by the trapezoid rule. The trace is
/// linearly interpolated at the window edges; outside the sampled range the nearest
/// sample is held.
pub fn integrate_power(t: &[f64], p: &[f64], t0: f64, t1: f64) -> f64 {
    let pts: Vec<(f64, f64)> = t.iter().copied().zip(p.iter().copied()).filter(|(_, y)| y.is_finite()).collect();
    if pts.is_empty() || t1 <= t0 {
        return f64::NAN;
    }
    let ts: Vec<f64> = pts.iter().map(|x| x.0).collect();
    let ps: Vec<f64> = pts.iter().map(|x| x.1).collect();
    let mut tt = vec![t0];
    let mut pp = vec![interp(t0, &ts, &ps)];
    for (x, y) in ts.iter().zip(&ps) {
        if *x > t0 && *x < t1 {
            tt.push(*x);
            pp.push(*y);
        }
    }
    tt.push(t1);
    pp.push(interp(t1, &ts, &ps));
    (1..tt.len()).map(|i| (pp[i] + pp[i - 1]) * (tt[i] - tt[i - 1]) / 2.0).sum()
}

/// numpy.interp semantics (clamped at the ends); `xs` must be ascending.
pub fn interp(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    if x <= xs[0] {
        return ys[0];
    }
    if x >= xs[xs.len() - 1] {
        return ys[ys.len() - 1];
    }
    let i = xs.partition_point(|&v| v <= x);
    let (x0, x1, y0, y1) = (xs[i - 1], xs[i], ys[i - 1], ys[i]);
    if x1 == x0 { y1 } else { y0 + (y1 - y0) * (x - x0) / (x1 - x0) }
}

/// |a - b| / |b|
pub fn rel_diff(a: f64, b: f64) -> f64 {
    if b == 0.0 || !a.is_finite() || !b.is_finite() {
        return f64::NAN;
    }
    (a - b).abs() / b.abs()
}

fn finite(xs: &[f64]) -> Vec<f64> {
    xs.iter().copied().filter(|x| x.is_finite()).collect()
}

pub fn mean(xs: &[f64]) -> f64 {
    let v = finite(xs);
    if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 }
}

pub fn max(xs: &[f64]) -> f64 {
    finite(xs).into_iter().fold(f64::NAN, |m, x| if m.is_nan() || x > m { x } else { m })
}

/// numpy.percentile with the default linear interpolation.
pub fn pct(xs: &[f64], q: f64) -> f64 {
    let mut v = finite(xs);
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let rank = q / 100.0 * (v.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    v[lo] + (v[hi] - v[lo]) * (rank - lo as f64)
}

/// Average number of in-flight requests over [t0, t1].
pub fn time_weighted_concurrency(intervals: &[(f64, f64)], t0: f64, t1: f64) -> f64 {
    if t1 <= t0 {
        return f64::NAN;
    }
    let busy: f64 = intervals.iter().map(|&(a, b)| (b.min(t1) - a.max(t0)).max(0.0)).sum();
    busy / (t1 - t0)
}

/// Median time between changes of a polled value (s).
pub fn update_period(t: &[f64], v: &[f64]) -> f64 {
    let changes: Vec<f64> = (1..t.len()).filter(|&i| v[i] != v[i - 1]).map(|i| t[i]).collect();
    if changes.len() < 3 {
        return f64::NAN;
    }
    let d: Vec<f64> = changes.windows(2).map(|w| w[1] - w[0]).collect();
    pct(&d, 50.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * b.abs().max(1.0)
    }

    #[test]
    fn constant_power_integrates_exactly() {
        let t: Vec<f64> = (0..=100).map(|i| i as f64 * 0.1).collect();
        assert!(close(integrate_power(&t, &vec![50.0; 101], 1.0, 9.0), 400.0));
    }

    #[test]
    fn edges_are_interpolated() {
        let e = integrate_power(&[0.0, 0.5, 1.0], &[0.0, 5.0, 10.0], 0.05, 0.95);
        assert!(close(e, 5.0 * (0.95f64.powi(2) - 0.05f64.powi(2))));
    }

    #[test]
    fn nan_samples_are_ignored() {
        let e = integrate_power(&[0.0, 1.0, 2.0], &[10.0, f64::NAN, 10.0], 0.0, 2.0);
        assert!(close(e, 20.0));
    }

    #[test]
    fn helpers() {
        assert!(close(rel_diff(105.0, 100.0), 0.05));
        assert!(rel_diff(1.0, 0.0).is_nan());
        assert!(close(time_weighted_concurrency(&[(0.0, 10.0), (0.0, 10.0), (5.0, 10.0)], 0.0, 10.0), 2.5));
        assert!(close(pct(&[1.0, 2.0, 3.0, 4.0], 50.0), 2.5));
        assert!(close(pct(&[1.0, 2.0, 3.0, 4.0, 5.0], 90.0), 4.6));
        let t: Vec<f64> = (0..1000).map(|i| i as f64 * 0.001).collect();
        let v: Vec<f64> = t.iter().map(|x| (x / 0.1).floor()).collect();
        assert!((update_period(&t, &v) - 0.1).abs() < 0.005);
    }
}
