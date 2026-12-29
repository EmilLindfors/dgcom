//! The build's provenance: the git commit the crate is built from and
//! whether its sources differ from it, for `dgcom::provenance`.
//!
//! Without git (a packaged crate, no repository) neither is set and the
//! provenance is the version alone.

use std::path::Path;
use std::process::Command;

/// The sources whose changes make a build differ from its commit.
const SOURCES: &[&str] = &["src", "Cargo.toml", "Cargo.lock", "build.rs"];

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn main() {
    for source in SOURCES {
        println!("cargo:rerun-if-changed={source}");
    }
    // A commit or a checkout writes HEAD's log and moves HEAD or its ref (loose,
    // or packed). Not the index: `git status` rewrites it, and each time the
    // crate would be compiled anew. A file that is not there would count as
    // changed in every build.
    let head = git(&["symbolic-ref", "-q", "HEAD"]);
    for file in ["HEAD", "logs/HEAD", "packed-refs"]
        .into_iter()
        .chain(head.as_deref())
    {
        // In a worktree some of them are in the main repository's directory
        let Some(path) = git(&["rev-parse", "--git-path", file]) else {
            return;
        };
        if Path::new(&path).exists() {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    let Some(commit) = git(&["rev-parse", "--short=12", "HEAD"]) else {
        return;
    };
    println!("cargo:rustc-env=DGCOM_GIT_COMMIT={commit}");
    let mut status = vec!["--no-optional-locks", "status", "--porcelain", "--"];
    status.extend(SOURCES);
    if let Some(changes) = git(&status) {
        let modified = if changes.is_empty() { "false" } else { "true" };
        println!("cargo:rustc-env=DGCOM_GIT_MODIFIED={modified}");
    }
}
