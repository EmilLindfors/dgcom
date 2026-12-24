//! `key=value` command-line options that remember which keys were read, so a
//! parser can refuse the ones it never asked for: a misspelt key, or one a
//! binary built before it existed does not know (a farm sweep with `site=`
//! once ran as plain tides that way, `notes/tech-debt.md` P6).

// Shared by several examples, each using a part
#![allow(dead_code)]

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

/// The command line's `key=value` options (a bare `key` has an empty value).
pub struct Arguments {
    values: HashMap<String, String>,
    read: RefCell<HashSet<String>>,
}

impl Arguments {
    /// The options of this process's command line.
    pub fn from_env() -> Self {
        Self::new(std::env::args().skip(1))
    }

    pub fn new(args: impl IntoIterator<Item = String>) -> Self {
        let values = args
            .into_iter()
            .map(|a| match a.split_once('=') {
                Some((k, v)) => (k.to_string(), v.to_string()),
                None => (a, String::new()),
            })
            .collect();
        Self {
            values,
            read: RefCell::default(),
        }
    }

    /// The value of `key` (`Some("")` for a flag), which counts as read
    /// whether it is given or not.
    pub fn get(&self, key: &str) -> Option<&String> {
        self.read.borrow_mut().insert(key.to_string());
        self.values.get(key)
    }

    /// Refuse the options no `get` asked for, once the parser is done; an
    /// option that only counts with another is one of them if its parser
    /// reads it only then.
    pub fn refuse_unread(&self) -> Result<(), String> {
        let read = self.read.borrow();
        let mut unread: Vec<&str> = self
            .values
            .keys()
            .filter(|k| !read.contains(k.as_str()))
            .map(String::as_str)
            .collect();
        if unread.is_empty() {
            return Ok(());
        }
        unread.sort_unstable();
        Err(format!(
            "unknown or unused option(s): {} (an option this binary does not \
             know, misspelt, or one that needs another option)",
            unread.join(", ")
        ))
    }

    /// The options given otherwise here than in `earlier`, by key: each
    /// with its value there and here (`None`: not given).
    pub fn changed_from<'a>(
        &'a self,
        earlier: &'a Arguments,
    ) -> Vec<(&'a str, Option<&'a str>, Option<&'a str>)> {
        let mut keys: Vec<&str> = self
            .values
            .keys()
            .chain(earlier.values.keys())
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        keys.dedup();
        keys.into_iter()
            .map(|k| {
                let value = |args: &'a Arguments| args.values.get(k).map(String::as_str);
                (k, value(earlier), value(self))
            })
            .filter(|(_, was, now)| was != now)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arguments(args: &[&str]) -> Arguments {
        Arguments::new(args.iter().map(|a| a.to_string()))
    }

    #[test]
    fn options_read_or_asked_for_pass() {
        let args = arguments(&["nx=60", "wind"]);
        assert_eq!(args.get("nx").map(String::as_str), Some("60"));
        assert_eq!(args.get("wind").map(String::as_str), Some(""));
        assert_eq!(args.get("ny"), None);
        assert_eq!(args.refuse_unread(), Ok(()));
    }

    #[test]
    fn options_nothing_read_are_refused() {
        let args = arguments(&["nx=60", "site=farm.txt", "nu=0.1", "flag"]);
        args.get("nx");
        let error = args.refuse_unread().unwrap_err();
        assert!(error.contains("flag, nu, site"), "{error}");
    }

    #[test]
    fn changes_are_the_keys_given_otherwise() {
        let earlier = arguments(&["levels=20", "mixing=k-omega", "wind", "nu=1"]);
        let now = arguments(&["levels=20", "mixing=k-epsilon", "cs=0.1", "nu=1"]);
        assert_eq!(
            now.changed_from(&earlier),
            [
                ("cs", None, Some("0.1")),
                ("mixing", Some("k-omega"), Some("k-epsilon")),
                ("wind", Some(""), None),
            ]
        );
    }
}
