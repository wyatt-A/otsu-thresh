use std::path::PathBuf;
use clap::Parser;
use array_lib::io_nrrd::{read_nrrd, write_nrrd};
use array_lib::nrrd_rs::header_defs::*;
use otsu_thresh::otsu_thresh;
use rayon::prelude::*;

#[derive(Parser,Debug)]
struct Args {

    /// input nhdr or nrrd
    input: PathBuf,

    /// output nhdr
    output: PathBuf,

}

fn main() -> Result<(), String> {

    let args = Args::parse();
    let (mut data,dims,mut header) = read_nrrd::<f64>(&args.input);
    match otsu_thresh(&data) {
        Some(t) => {
            data.par_iter_mut().for_each(|x|{
                if *x < t {
                    *x = 0.;
                }else {
                    *x = 1.;
                }
            });
        },
        None => {
            Err("failed to find otsu threshold".to_string())?;
        }
    }

    let bin:Vec<u8> = data.into_par_iter().map(|x| x as u8).collect();
    header.dtype = DType::uint8;
    write_nrrd(args.output, &bin, dims, Some(&header), false, header.encoding);
    Ok(())

}