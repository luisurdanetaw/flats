//! The cases every SDK shares (`sdk/conformance`), through the C ABI.

mod conformance_driver;

use std::panic::{AssertUnwindSafe, catch_unwind};

use conformance_driver::{Case, Driver, files, parse};

const SDK: &str = "c";

/// `Err` says which line went wrong, and how.
fn run(case: &Case) -> Result<(), String> {
    let mut db = Driver::new();
    for (step, want, line) in &case.steps {
        let got = db.run(step);
        if got != *want {
            return Err(format!(
                "line {line}: {step:?}\n  want {want:?}\n  got  {got:?}"
            ));
        }
    }
    Ok(())
}

#[test]
fn every_case_holds() {
    let mut failures = Vec::new();
    for file in files() {
        for case in parse(&std::fs::read_to_string(&file).expect("read the cases")) {
            if case.skip.iter().any(|(sdk, _)| sdk == SDK) {
                continue;
            }
            let result = catch_unwind(AssertUnwindSafe(|| run(&case)))
                .unwrap_or_else(|_| Err("panicked (see above)".into()));
            let known = case.known.iter().any(|(sdk, _)| sdk == SDK);
            match result {
                Err(why) if !known => {
                    failures.push(format!("{}: {}\n  {why}", file.display(), case.name));
                }
                Ok(()) if known => failures.push(format!(
                    "{}: {}\n  passes now: remove its `known {SDK}` line",
                    file.display(),
                    case.name
                )),
                _ => {}
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}
