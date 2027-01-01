//! tinyasr-cli: transcribe one 16 kHz mono 16-bit WAV with a TinyASR model.
//!
//! Upstream `dkaraush/tinyasr` is a library and has no CLI, so we ship this
//! small one. The model and VAD files must be uncompressed:
//!   gunzip -k zu.tzf.gz silero_vad.onnx.gz
//!
//! Usage:
//!   tinyasr-cli --lang zu --model zu.tzf --vad silero_vad.onnx \
//!               --wav clip.wav [--out hyp.txt] [--beam 4] [--threads 4]

use std::env;
use std::fs;
use std::process::ExitCode;

struct Args {
    lang: String,
    model: String,
    vad: String,
    wav: String,
    out: Option<String>,
    beam: usize,
    threads: usize,
}

fn parse_args() -> Result<Args, String> {
    let mut lang = None;
    let mut model = None;
    let mut vad = None;
    let mut wav = None;
    let mut out = None;
    let mut beam = 4usize;
    let mut threads = 4usize;

    let mut it = env::args().skip(1);
    while let Some(key) = it.next() {
        let mut val = || it.next().ok_or(format!("missing value for {key}"));
        match key.as_str() {
            "--lang" => lang = Some(val()?),
            "--model" => model = Some(val()?),
            "--vad" => vad = Some(val()?),
            "--wav" => wav = Some(val()?),
            "--out" => out = Some(val()?),
            "--beam" => beam = val()?.parse().map_err(|_| "bad --beam")?,
            "--threads" => threads = val()?.parse().map_err(|_| "bad --threads")?,
            "-h" | "--help" => return Err("see usage in source header".into()),
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(Args {
        lang: lang.ok_or("missing --lang")?,
        model: model.ok_or("missing --model")?,
        vad: vad.ok_or("missing --vad")?,
        wav: wav.ok_or("missing --wav")?,
        out,
        beam,
        threads,
    })
}

/// Read a 16 kHz mono 16-bit PCM WAV into f32 samples in [-1, 1].
fn read_wav(path: &str) -> Result<Vec<f32>, String> {
    let data = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err(format!("{path}: not a RIFF/WAVE file"));
    }
    let mut pos = 12usize;
    let mut fmt_ok = false;
    let mut pcm: Option<&[u8]> = None;
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(size).min(data.len());
        let body = &data[body_start..body_end];
        match id {
            b"fmt " if body.len() >= 16 => {
                let format = u16::from_le_bytes([body[0], body[1]]);
                let channels = u16::from_le_bytes([body[2], body[3]]);
                let rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                let bits = u16::from_le_bytes([body[14], body[15]]);
                if format != 1 || channels != 1 || rate != 16000 || bits != 16 {
                    return Err(format!(
                        "{path}: need 16 kHz mono 16-bit PCM, got {rate} Hz, {channels} ch, {bits} bit, format {format}"
                    ));
                }
                fmt_ok = true;
            }
            b"data" => pcm = Some(body),
            _ => {}
        }
        pos = body_end + (size & 1); // chunks are word-aligned
    }
    if !fmt_ok {
        return Err(format!("{path}: missing fmt chunk"));
    }
    let pcm = pcm.ok_or(format!("{path}: missing data chunk"))?;
    let samples = pcm
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
        .collect();
    Ok(samples)
}

fn run(args: &Args) -> Result<String, String> {
    let pcm = read_wav(&args.wav)?;
    let mut models = tinyasr::Models::load_file(&args.model, &args.vad).map_err(str::to_string)?;
    models.set_threads(args.threads);
    let mut tr = tinyasr::Transcription::new(&models, &args.lang, args.beam).map_err(str::to_string)?;
    tr.push(&pcm);
    tr.finish();
    let mut text = String::new();
    for words in tr {
        for w in words {
            if !w.join {
                text.push(' ');
            }
            text.push_str(&w.text);
        }
    }
    Ok(text.trim().to_string())
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("tinyasr-cli: {e}");
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(text) => {
            match &args.out {
                Some(path) => {
                    if let Err(e) = fs::write(path, format!("{text}\n")) {
                        eprintln!("tinyasr-cli: write {path}: {e}");
                        return ExitCode::from(1);
                    }
                }
                None => println!("{text}"),
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("tinyasr-cli: {e}");
            ExitCode::from(1)
        }
    }
}
