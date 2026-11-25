//! Native kernel of the Curve-PQ metric: for one well it resamples every curve, cuts the windows,
//! and returns for every window the matrix F of pair scores (rows: predicted curves, columns: annotated curves).
//! The assignment (Hungarian) and the final mean are done by the caller.
//!
//! Everything here mirrors metric.py (_sample, _clip_window, _pair_f): same step, same inclusive bounds,
//! same minimum run length, same "within TAU" test.
use std::panic::catch_unwind;

const TAU: f64 = 4.0;
const STEP: f64 = 1.0;
const MIN_PTS: usize = 50; // MIN_LEN / STEP
const PAIR_F_MIN: f64 = 0.5;
const CELL: f64 = TAU;

type P2 = [f64; 2];

/// Same points as metric._sample (np.interp on arc length, step STEP, last point = end of the polyline).
fn resample(pts: &[P2]) -> Vec<P2> {
    let n = pts.len();
    let mut s = Vec::with_capacity(n);
    s.push(0.0f64);
    for k in 1..n {
        let d = (pts[k][0] - pts[k - 1][0]).hypot(pts[k][1] - pts[k - 1][1]);
        s.push(s[k - 1] + d);
    }
    let length = s[n - 1];
    if length == 0.0 {
        return vec![pts[0]];
    }
    let m = (length / STEP).ceil() as usize;
    let mut out = Vec::with_capacity(m + 1);
    let mut j = 0usize;
    for i in 0..=m {
        let t = if i < m { i as f64 * STEP } else { length };
        while j + 1 < n && s[j + 1] <= t {
            j += 1;
        }
        if j == n - 1 {
            out.push(pts[n - 1]);
        } else if s[j] == t {
            out.push(pts[j]);
        } else {
            let den = s[j + 1] - s[j];
            let sx = (pts[j + 1][0] - pts[j][0]) / den;
            let sy = (pts[j + 1][1] - pts[j][1]) / den;
            out.push([sx * (t - s[j]) + pts[j][0], sy * (t - s[j]) + pts[j][1]]);
        }
    }
    out
}

const LONG_PART: usize = 256; // longer parts get a depth index, shorter ones are scanned

struct Part {
    pts: Vec<P2>,
    order: Vec<u32>, // indices sorted by depth (long parts only)
    curve: usize,
    ymin: f64,
    ymax: f64,
}

struct Curves {
    parts: Vec<Part>,
    n_curves: usize,
}

fn make_part(raw: &[P2], curve: usize) -> Part {
    let r = resample(raw);
    let (mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY);
    for q in &r {
        ymin = ymin.min(q[1]);
        ymax = ymax.max(q[1]);
    }
    let mut order: Vec<u32> = Vec::new();
    if r.len() > LONG_PART {
        order = (0..r.len() as u32).collect();
        order.sort_by(|&a, &b| r[a as usize][1].partial_cmp(&r[b as usize][1]).unwrap());
    }
    Part { pts: r, order, curve, ymin, ymax }
}

unsafe fn load(pts: *const f64, n_parts: usize, lens: *const i64, curve_of: *const i64, n_curves: usize) -> Curves {
    let mut parts = Vec::with_capacity(n_parts);
    let mut at = 0usize;
    for k in 0..n_parts {
        let len = *lens.add(k) as usize;
        let raw = std::slice::from_raw_parts((pts as *const P2).add(at), len);
        at += len;
        parts.push(make_part(raw, *curve_of.add(k) as usize));
    }
    Curves { parts, n_curves }
}

// ---- JSON of a cell: [[ [x,y], [x,y], null, ... ], ...] -------------------------------------------------------
// Only the clean form is handled. Anything else (bad JSON, NaN, limits exceeded, a curve without two points)
// makes the parser give up, and the caller falls back to the Python parser, which produces the participant's error text.

const MAX_CURVES: usize = 300;
const MAX_POINTS: usize = 5_000_000;
const MAX_COORD: f64 = 1_000_000.0;
const MAX_CURVE_LENGTH: f64 = 2_000_000.0;

struct Json<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> Json<'a> {
    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn eat(&mut self, c: u8) -> Option<()> {
        self.ws();
        if self.i < self.s.len() && self.s[self.i] == c {
            self.i += 1;
            Some(())
        } else {
            None
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.ws();
        self.s.get(self.i).copied()
    }
    /// A number written exactly as JSON allows: -?(0|[1-9][0-9]*)(.[0-9]+)?([eE][+-]?[0-9]+)?
    fn number(&mut self) -> Option<f64> {
        self.ws();
        let start = self.i;
        let s = self.s;
        let mut i = self.i;
        if i < s.len() && s[i] == b'-' {
            i += 1;
        }
        match s.get(i) {
            Some(b'0') => i += 1,
            Some(b'1'..=b'9') => {
                while i < s.len() && s[i].is_ascii_digit() {
                    i += 1;
                }
            }
            _ => return None,
        }
        if i < s.len() && s[i] == b'.' {
            i += 1;
            let d = i;
            while i < s.len() && s[i].is_ascii_digit() {
                i += 1;
            }
            if i == d {
                return None;
            }
        }
        if i < s.len() && (s[i] == b'e' || s[i] == b'E') {
            i += 1;
            if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
                i += 1;
            }
            let d = i;
            while i < s.len() && s[i].is_ascii_digit() {
                i += 1;
            }
            if i == d {
                return None;
            }
        }
        self.i = i;
        let (neg, d0) = if s[start] == b'-' { (true, start + 1) } else { (false, start) };
        let v: f64 = if i - d0 <= 15 && s[d0..i].iter().all(|c| c.is_ascii_digit()) {
            let mut n: u64 = 0;
            for &c in &s[d0..i] {
                n = n * 10 + (c - b'0') as u64;
            }
            if neg { -(n as f64) } else { n as f64 }
        } else {
            std::str::from_utf8(&s[start..i]).ok()?.parse().ok()?
        };
        if v.is_finite() && v.abs() <= MAX_COORD {
            Some(v)
        } else {
            None
        }
    }
}

fn parse_cell(bytes: &[u8], check_length: bool) -> Option<Curves> {
    let mut j = Json { s: bytes, i: 0 };
    let mut parts: Vec<Part> = Vec::new();
    let mut n_curves = 0usize;
    let mut total = 0usize;
    j.eat(b'[')?;
    if j.peek()? == b']' {
        j.i += 1;
    } else {
        loop {
            if n_curves >= MAX_CURVES {
                return None;
            }
            j.eat(b'[')?;
            let mut pts: Vec<P2> = Vec::new();
            let mut cuts: Vec<usize> = vec![0];
            if j.peek()? == b']' {
                return None;
            }
            loop {
                if j.peek()? == b'n' {
                    if j.s.len() < j.i + 4 || &j.s[j.i..j.i + 4] != b"null" {
                        return None;
                    }
                    j.i += 4;
                    cuts.push(pts.len());
                } else {
                    j.eat(b'[')?;
                    let x = j.number()?;
                    j.eat(b',')?;
                    let y = j.number()?;
                    j.eat(b']')?;
                    total += 1;
                    if total > MAX_POINTS {
                        return None;
                    }
                    pts.push([x, y]);
                }
                match j.peek()? {
                    b',' => j.i += 1,
                    b']' => {
                        j.i += 1;
                        break;
                    }
                    _ => return None,
                }
            }
            cuts.push(pts.len());
            let before = parts.len();
            for w in cuts.windows(2) {
                let part = &pts[w[0]..w[1]];
                if part.len() < 2 {
                    continue;
                }
                if check_length {
                    let mut len = 0.0f64;
                    for k in 1..part.len() {
                        len += (part[k][0] - part[k - 1][0]).hypot(part[k][1] - part[k - 1][1]);
                    }
                    if len > MAX_CURVE_LENGTH {
                        return None;
                    }
                }
                parts.push(make_part(part, n_curves));
            }
            if parts.len() == before {
                return None;
            }
            n_curves += 1;
            match j.peek()? {
                b',' => j.i += 1,
                b']' => {
                    j.i += 1;
                    break;
                }
                _ => return None,
            }
        }
    }
    j.ws();
    if j.i != bytes.len() {
        return None;
    }
    Some(Curves { parts, n_curves })
}

fn cut_window(c: &Curves, rects: &[[f64; 4]], out: &mut Vec<Vec<P2>>) {
    for v in out.iter_mut() {
        v.clear();
    }
    let ya = rects.iter().map(|r| r[1]).fold(f64::INFINITY, f64::min);
    let yb = rects.iter().map(|r| r[3]).fold(f64::NEG_INFINITY, f64::max);
    let inside = |q: P2| rects.iter().any(|r| q[0] >= r[0] && q[0] <= r[2] && q[1] >= r[1] && q[1] <= r[3]);
    let mut idx: Vec<u32> = Vec::new();
    for p in &c.parts {
        if p.ymax < ya || p.ymin > yb {
            continue;
        }
        if p.order.is_empty() {
            let n = p.pts.len();
            let mut t = 0usize;
            while t < n {
                if !inside(p.pts[t]) {
                    t += 1;
                    continue;
                }
                let mut e = t + 1;
                while e < n && inside(p.pts[e]) {
                    e += 1;
                }
                if e - t >= MIN_PTS {
                    out[p.curve].extend_from_slice(&p.pts[t..e]);
                }
                t = e;
            }
            continue;
        }
        let lo = p.order.partition_point(|&i| p.pts[i as usize][1] < ya);
        let hi = p.order.partition_point(|&i| p.pts[i as usize][1] <= yb);
        if hi <= lo {
            continue;
        }
        idx.clear();
        idx.extend_from_slice(&p.order[lo..hi]);
        idx.sort_unstable();
        let mut t = 0usize;
        while t < idx.len() {
            if !inside(p.pts[idx[t] as usize]) {
                t += 1;
                continue;
            }
            let mut e = t + 1;
            while e < idx.len() && idx[e] == idx[e - 1] + 1 && inside(p.pts[idx[e] as usize]) {
                e += 1;
            }
            if e - t >= MIN_PTS {
                for k in t..e {
                    out[p.curve].push(p.pts[idx[k] as usize]);
                }
            }
            t = e;
        }
    }
}

const MAX_CELLS: usize = 40_000_000;
const NONE: u32 = u32::MAX;

#[derive(Default)]
struct Scratch {
    head: Vec<u32>,
    next: Vec<u32>,
    cell: Vec<u32>,
}

fn cell_of(q: P2) -> (i64, i64) {
    ((q[0] / CELL).floor() as i64, (q[1] / CELL).floor() as i64)
}

fn count_close_generic(
    pred: &[P2],
    pred_curve: &[u32],
    ann: &[P2],
    ann_curve: &[u32],
    np: usize,
    ng: usize,
    sc: &mut Scratch,
) -> Option<(Vec<u32>, Vec<u32>)> {
    let (mut minx, mut miny, mut maxx, mut maxy) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
    for q in ann {
        let (cx, cy) = cell_of(*q);
        minx = minx.min(cx);
        maxx = maxx.max(cx);
        miny = miny.min(cy);
        maxy = maxy.max(cy);
    }
    let (w, h) = ((maxx - minx + 1) as usize, (maxy - miny + 1) as usize);
    if w.checked_mul(h)? > MAX_CELLS {
        return None;
    }
    if sc.head.len() < w * h {
        sc.head.resize(w * h, NONE);
    }
    sc.next.clear();
    sc.next.resize(ann.len(), NONE);
    sc.cell.clear();
    for (i, q) in ann.iter().enumerate() {
        let (cx, cy) = cell_of(*q);
        let c = ((cy - miny) as usize * w + (cx - minx) as usize) as u32;
        sc.cell.push(c);
        sc.next[i] = sc.head[c as usize];
        sc.head[c as usize] = i as u32;
    }
    let mut prec = vec![0u32; np * ng];
    let mut rec = vec![0u32; np * ng];
    let mut seen_by_point = vec![usize::MAX; ng];
    let mut last_curve = vec![u32::MAX; ann.len()];
    let reach2 = (TAU + 1e-9) * (TAU + 1e-9);
    let mut cur = (i64::MIN, i64::MIN);
    let mut cand: Vec<(f64, f64, u32, u32)> = Vec::new();
    for (i, p) in pred.iter().enumerate() {
        let (cx, cy) = cell_of(*p);
        let pc = pred_curve[i];
        if (cx, cy) != cur {
            cur = (cx, cy);
            cand.clear();
            for dy in -1..=1i64 {
                let ry = cy + dy - miny;
                if ry < 0 || ry >= h as i64 {
                    continue;
                }
                for dx in -1..=1i64 {
                    let rx = cx + dx - minx;
                    if rx < 0 || rx >= w as i64 {
                        continue;
                    }
                    let mut ai = sc.head[ry as usize * w + rx as usize];
                    while ai != NONE {
                        let q = ann[ai as usize];
                        cand.push((q[0], q[1], ann_curve[ai as usize], ai));
                        ai = sc.next[ai as usize];
                    }
                }
            }
        }
        for &(qx, qy, gc, ai) in &cand {
            let (ddx, ddy) = (qx - p[0], qy - p[1]);
            if ddx * ddx + ddy * ddy <= reach2 {
                let gc = gc as usize;
                let at = pc as usize * ng + gc;
                if seen_by_point[gc] != i {
                    seen_by_point[gc] = i;
                    prec[at] += 1;
                }
                if last_curve[ai as usize] != pc {
                    last_curve[ai as usize] = pc;
                    rec[at] += 1;
                }
            }
        }
    }
    for &c in &sc.cell {
        sc.head[c as usize] = NONE;
    }
    Some((prec, rec))
}

fn count_close(
    pred: &[P2],
    pred_curve: &[u32],
    ann: &[P2],
    ann_curve: &[u32],
    np: usize,
    ng: usize,
    sc: &mut Scratch,
) -> Option<(Vec<u32>, Vec<u32>)> {
    if ng > 64 {
        return count_close_generic(pred, pred_curve, ann, ann_curve, np, ng, sc);
    }
    let (mut minx, mut miny, mut maxx, mut maxy) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
    for q in ann {
        let (cx, cy) = cell_of(*q);
        minx = minx.min(cx);
        maxx = maxx.max(cx);
        miny = miny.min(cy);
        maxy = maxy.max(cy);
    }
    let (w, h) = ((maxx - minx + 1) as usize, (maxy - miny + 1) as usize);
    if w.checked_mul(h)? > MAX_CELLS {
        return None;
    }
    if sc.head.len() < w * h {
        sc.head.resize(w * h, NONE);
    }
    sc.next.clear();
    sc.next.resize(ann.len(), NONE);
    sc.cell.clear();
    for (i, q) in ann.iter().enumerate() {
        let (cx, cy) = cell_of(*q);
        let c = ((cy - miny) as usize * w + (cx - minx) as usize) as u32;
        sc.cell.push(c);
        sc.next[i] = sc.head[c as usize];
        sc.head[c as usize] = i as u32;
    }
    let mut range = vec![(0usize, 0usize); ng];
    for (i, &c) in ann_curve.iter().enumerate() {
        let c = c as usize;
        if range[c].1 == 0 {
            range[c].0 = i;
        }
        range[c].1 = i + 1;
    }
    let mut prec = vec![0u32; np * ng];
    let mut rec = vec![0u32; np * ng];
    let mut bits = vec![0u64; (ann.len() + 63) / 64];
    let reach2 = (TAU + 1e-9) * (TAU + 1e-9);
    let mut cur = (i64::MIN, i64::MIN);
    let mut cand: Vec<(f64, f64, u32, u32)> = Vec::new();
    let mut open: Option<u32> = None;
    let flush = |pc: u32, bits: &mut Vec<u64>, rec: &mut Vec<u32>| {
        for gc in 0..ng {
            let (s, e) = range[gc];
            let mut n = 0u32;
            let mut k = s;
            while k < e {
                if k & 63 == 0 && k + 64 <= e {
                    n += bits[k >> 6].count_ones();
                    k += 64;
                } else {
                    n += ((bits[k >> 6] >> (k & 63)) & 1) as u32;
                    k += 1;
                }
            }
            rec[pc as usize * ng + gc] += n;
        }
        for b in bits.iter_mut() {
            *b = 0;
        }
    };
    for (i, p) in pred.iter().enumerate() {
        let pc = pred_curve[i];
        if open != Some(pc) {
            if let Some(prev) = open {
                flush(prev, &mut bits, &mut rec);
            }
            open = Some(pc);
        }
        let (cx, cy) = cell_of(*p);
        if (cx, cy) != cur {
            cur = (cx, cy);
            cand.clear();
            for dy in -1..=1i64 {
                let ry = cy + dy - miny;
                if ry < 0 || ry >= h as i64 {
                    continue;
                }
                for dx in -1..=1i64 {
                    let rx = cx + dx - minx;
                    if rx < 0 || rx >= w as i64 {
                        continue;
                    }
                    let mut ai = sc.head[ry as usize * w + rx as usize];
                    while ai != NONE {
                        let q = ann[ai as usize];
                        cand.push((q[0], q[1], ann_curve[ai as usize], ai));
                        ai = sc.next[ai as usize];
                    }
                }
            }
        }
        let mut mask = 0u64;
        for &(qx, qy, gc, ai) in &cand {
            let (ddx, ddy) = (qx - p[0], qy - p[1]);
            let hit = (ddx * ddx + ddy * ddy <= reach2) as u64;
            mask |= hit << gc;
            bits[(ai >> 6) as usize] |= hit << (ai & 63);
        }
        while mask != 0 {
            let gc = mask.trailing_zeros() as usize;
            prec[pc as usize * ng + gc] += 1;
            mask &= mask - 1;
        }
    }
    if let Some(prev) = open {
        flush(prev, &mut bits, &mut rec);
    }
    for &c in &sc.cell {
        sc.head[c as usize] = NONE;
    }
    Some((prec, rec))
}

fn well(g: &Curves, p: &Curves, zone: &[[f64; 4]], chunk: f64) -> Option<Vec<f64>> {
    let mut out: Vec<f64> = Vec::new();
    let zy0 = zone.iter().map(|r| r[1]).fold(f64::INFINITY, f64::min);
    let zy1 = zone.iter().map(|r| r[3]).fold(f64::NEG_INFINITY, f64::max);
    let first = (zy0 / chunk).floor() * chunk;
    let mut sc = Scratch::default();
    let mut gw: Vec<Vec<P2>> = vec![Vec::new(); g.n_curves];
    let mut pw: Vec<Vec<P2>> = vec![Vec::new(); p.n_curves];
    let mut i = 0u64;
    loop {
        let ya = first + i as f64 * chunk;
        i += 1;
        if ya >= zy1 {
            break;
        }
        let rects: Vec<[f64; 4]> = zone
            .iter()
            .map(|r| [r[0], r[1].max(ya), r[2], r[3].min(ya + chunk)])
            .filter(|r| r[3] > r[1])
            .collect();
        if rects.is_empty() {
            continue;
        }
        cut_window(g, &rects, &mut gw);
        let gc: Vec<usize> = (0..g.n_curves).filter(|&c| !gw[c].is_empty()).collect();
        if gc.is_empty() {
            continue;
        }
        cut_window(p, &rects, &mut pw);
        let pc: Vec<usize> = (0..p.n_curves).filter(|&c| !pw[c].is_empty()).collect();
        let (ng, np) = (gc.len(), pc.len());
        let wlen: usize = gc.iter().map(|&c| gw[c].len()).sum();
        out.extend_from_slice(&[ng as f64, np as f64, wlen as f64]);
        if np == 0 {
            continue;
        }
        let mut gpts = Vec::new();
        let mut gcur = Vec::new();
        let mut glen = vec![0usize; ng];
        for (k, &c) in gc.iter().enumerate() {
            glen[k] = gw[c].len();
            gpts.extend_from_slice(&gw[c]);
            gcur.extend(std::iter::repeat(k as u32).take(gw[c].len()));
        }
        let mut ppts = Vec::new();
        let mut pcur = Vec::new();
        let mut plen = vec![0usize; np];
        for (k, &c) in pc.iter().enumerate() {
            plen[k] = pw[c].len();
            ppts.extend_from_slice(&pw[c]);
            pcur.extend(std::iter::repeat(k as u32).take(pw[c].len()));
        }
        let (prec, rec) = count_close(&ppts, &pcur, &gpts, &gcur, np, ng, &mut sc)?;
        for r in 0..np {
            for c in 0..ng {
                let pr = prec[r * ng + c] as f64 / plen[r] as f64;
                let rc = rec[r * ng + c] as f64 / glen[c] as f64;
                let tot = pr + rc;
                let mut f = if tot > 0.0 { 2.0 * pr * rc / tot } else { 0.0 };
                if f < PAIR_F_MIN {
                    f = 0.0;
                }
                out.push(f);
            }
        }
    }
    Some(out)
}

#[no_mangle]
pub unsafe extern "C" fn wm_windows(
    g_pts: *const f64,
    g_n_parts: i64,
    g_lens: *const i64,
    g_curve: *const i64,
    g_n_curves: i64,
    p_pts: *const f64,
    p_n_parts: i64,
    p_lens: *const i64,
    p_curve: *const i64,
    p_n_curves: i64,
    zone: *const f64,
    n_zone: i64,
    chunk: f64,
    out_len: *mut i64,
) -> *mut f64 {
    let r = catch_unwind(|| {
        let g = load(g_pts, g_n_parts as usize, g_lens, g_curve, g_n_curves as usize);
        let p = load(p_pts, p_n_parts as usize, p_lens, p_curve, p_n_curves as usize);
        let z: Vec<[f64; 4]> = (0..n_zone as usize)
            .map(|k| [*zone.add(4 * k), *zone.add(4 * k + 1), *zone.add(4 * k + 2), *zone.add(4 * k + 3)])
            .collect();
        well(&g, &p, &z, chunk)
    });
    match r {
        Ok(Some(v)) => {
            let mut b = v.into_boxed_slice();
            *out_len = b.len() as i64;
            let ptr = b.as_mut_ptr();
            std::mem::forget(b);
            ptr
        }
        _ => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn wm_free(ptr: *mut f64, len: i64) {
    if !ptr.is_null() {
        drop(Box::from_raw(std::slice::from_raw_parts_mut(ptr, len as usize)));
    }
}

#[no_mangle]
pub unsafe extern "C" fn wm_well(
    g_json: *const u8,
    g_len: i64,
    p_json: *const u8,
    p_len: i64,
    zone: *const f64,
    n_zone: i64,
    chunk: f64,
    out_len: *mut i64,
) -> *mut f64 {
    let r = catch_unwind(|| {
        let g = parse_cell(std::slice::from_raw_parts(g_json, g_len as usize), false)?;
        let p = parse_cell(std::slice::from_raw_parts(p_json, p_len as usize), true)?;
        let z: Vec<[f64; 4]> = (0..n_zone as usize)
            .map(|k| [*zone.add(4 * k), *zone.add(4 * k + 1), *zone.add(4 * k + 2), *zone.add(4 * k + 3)])
            .collect();
        well(&g, &p, &z, chunk)
    });
    match r {
        Ok(Some(v)) => {
            let mut b = v.into_boxed_slice();
            *out_len = b.len() as i64;
            let ptr = b.as_mut_ptr();
            std::mem::forget(b);
            ptr
        }
        _ => std::ptr::null_mut(),
    }
}
