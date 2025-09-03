use rayon::prelude::*;

pub fn otsu_thresh(x:&[f64]) -> Option<f64> {
    let mut x = x.to_vec();
    let (min,max) = scale_data(&mut x).expect("data contains bad values");
    let hist = bin_data_u8(&x);
    let bin = otsu_threshold_from_hist(&hist)?;
    let t = bin as f64 / 255.;
    let t_native = t * (max - min) + min;
    Some(t_native)
}

/// returns the bin index of the otsu-threshold given bin counts
pub fn otsu_threshold_from_hist(hist: &[u64]) -> Option<usize> {
    if hist.len() < 2 {
        return None;
    }
    let total: f64 = hist.iter().map(|&c| c as f64).sum();
    if total == 0.0 {
        return None; // empty image
    }

    let sum_total: f64 = hist
        .iter()
        .enumerate()
        .map(|(i, &c)| (i as f64) * (c as f64))
        .sum();

    let mut w_b = 0f64;    // background weight
    let mut sum_b = 0f64;  // sum of intensities in background
    let mut max_var = -1f64;
    let mut best_t: Option<usize> = None;

    for t in 0..hist.len() - 1 {
        let c = hist[t] as f64;
        w_b += c;
        if w_b == 0.0 {
            continue;
        }
        let w_f = total - w_b;
        if w_f == 0.0 {
            break;
        }

        sum_b += (t as f64) * c;

        let m_b = sum_b / w_b;
        let m_f = (sum_total - sum_b) / w_f;
        let diff = m_b - m_f;
        let between_var = w_b * w_f * diff * diff;

        if between_var > max_var {
            max_var = between_var;
            best_t = Some(t);
        }
    }

    best_t
}

/// scales data between 0 and 1. If all values are finite, Ok((min,max)) is returned, otherwise,
/// Err(n_badppoints) is returned. The scaling is `x <- (x - min) /  (max - min)`
pub fn scale_data(x:&mut [f64]) -> Result<(f64,f64),usize> {

    if x.is_empty() {
        return Err(0)
    }

    let n_badpoints = x.par_iter().filter(|x|!x.is_finite()).count();
    if n_badpoints != 0 {
        return Err(n_badpoints)
    }

    let min = *x.par_iter().filter(|x|x.is_finite()).min_by(|a,b| a.partial_cmp(b).unwrap()).expect("failed to find min");
    let max = *x.par_iter().filter(|x|x.is_finite()).max_by(|a,b| a.partial_cmp(b).unwrap()).expect("failed to find max");

    if (min == max) && min != 0. {
        x.par_iter_mut().for_each(|x| *x = 1.);
    }

    x.par_iter_mut().for_each(|x| {
        *x = (*x - min) / (max - min);
    });

    Ok((min,max))
}

/// build a 256-bin historgram for normalized data on the interval \[0,1\]
pub fn bin_data_u8(x:&[f64]) -> [u64;256] {
    let mut hist = [0u64; 256];
    x.iter().for_each(|x| {
        let idx = (x * u8::MAX as f64).floor() as usize;
        hist[idx] += 1;
    });
    hist
}



#[cfg(test)]
mod tests {
    use std::fmt::format;
    use std::fs::File;
    use std::io::Read;
    use super::*;

    #[test]
    fn it_works() {

        let mut f = File::open("test_distr.txt").unwrap();
        let mut data = String::new();
        f.read_to_string(&mut data).unwrap();

        let mut data:Vec<f64> = data.split(',').map(|val| val.trim().parse::<f64>().expect(&format!("failed to parse {val}"))).collect();
        let (min,max) = scale_data(&mut data).expect("data contains bad values");
        let hist = bin_data_u8(&data);
        let bin = otsu_threshold_from_hist(&hist).expect("couldn't find threshold from hist");

        let t = bin as f64 / 255.;
        assert!((0.50588235294117 - t).abs() < 0.00001);

        let t_native = t * (max - min) + min;

        println!("bin = {bin}");
        println!("t = {t}");
        println!("t native = {t_native}");

    }

}
