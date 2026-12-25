//! The command line of a tool that reads a case file:
//! `<case.toml> [--set key.path=value]... [option=value]...`.

use std::path::Path;

use dgcom::case::CaseFile;

use super::arguments::Arguments;

/// The case named first on this process's command line, with its `--set`
/// overrides (as `dgcom run` takes them), and the tool's own options.
pub fn read() -> Result<(CaseFile, Arguments), String> {
    let (mut path, mut overrides, mut options) = (None, Vec::new(), Vec::new());
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--set" {
            overrides.push(args.next().ok_or("--set needs key.path=value")?);
        } else if path.is_none() {
            path = Some(arg);
        } else {
            options.push(arg);
        }
    }
    let path = path.ok_or("usage: <case.toml> [--set key.path=value]... [option=value]...")?;
    let case = CaseFile::read(Path::new(&path), &overrides).map_err(|e| e.to_string())?;
    Ok((case, Arguments::new(options)))
}
