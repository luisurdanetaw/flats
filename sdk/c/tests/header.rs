//! `include/flats.h` against the Rust that implements it.
//!
//! The linker checks names, never types: a header that says `int64_t` for a
//! function taking an `int32_t` links, and then reads garbage. `smoke.c`
//! calls what it calls; this compares every declaration, constant and field.

use std::collections::BTreeMap;
use std::mem::{align_of, offset_of, size_of};

use flats_c::*;

const HEADER: &str = include_str!("../include/flats.h");
const SOURCE: &str = include_str!("../src/lib.rs");

/// The header's code, without comments and preprocessor lines.
fn header_code() -> String {
    let mut code = String::new();
    let mut rest = HEADER;
    while let Some(start) = rest.find("/*") {
        code.push_str(&rest[..start]);
        rest = &rest[start + rest[start..].find("*/").expect("a closed comment") + 2..];
    }
    code.push_str(rest);
    code.lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .collect::<Vec<_>>()
        .join("\n")
}

/// A C type as the Rust one it must be, e.g. `const char *` as `*const c_char`.
fn from_c(c: &str) -> String {
    let stars = c.matches('*').count();
    let constant = c.contains("const ");
    let base = c.replace('*', " ").replace("const ", " ");
    let base = match base.trim() {
        "void" if stars == 0 => return "()".into(),
        "char" => "c_char",
        "int" => "i32",
        "int64_t" => "i64",
        "size_t" => "usize",
        "double" => "f64",
        "float" => "f32",
        other => other,
    };
    match (stars, constant) {
        (0, _) => base.into(),
        (1, true) => format!("*const {base}"),
        (1, false) => format!("*mut {base}"),
        (2, false) => format!("*mut *mut {base}"),
        _ => panic!("no rule for {c:?}"),
    }
}

/// `const char *path` split into its type and its name.
fn declarator(s: &str) -> (&str, &str) {
    let s = s.trim();
    let at = s
        .rfind(|c: char| !c.is_alphanumeric() && c != '_')
        .expect("a type and a name");
    (&s[..=at], &s[at + 1..])
}

type Signatures = BTreeMap<String, (String, Vec<String>)>;

fn in_header() -> Signatures {
    let code = header_code();
    let mut found = Signatures::new();
    for statement in code.split(';') {
        let Some((head, args)) = statement.split_once('(') else {
            continue;
        };
        // `extern "C" {` stands before the first one.
        let head = head.rsplit(['}', '{']).next().expect("a last part");
        let (ret, name) = declarator(head);
        let args = args.trim().trim_end_matches(')').trim();
        let args = match args {
            "void" => Vec::new(),
            _ => args.split(',').map(|a| from_c(declarator(a).0)).collect(),
        };
        found.insert(name.into(), (from_c(ret), args));
    }
    found
}

fn in_source() -> Signatures {
    let mut found = Signatures::new();
    for part in SOURCE.split("extern \"C\" fn ").skip(1) {
        let (name, rest) = part.split_once('(').expect("arguments");
        if !name.starts_with("flats_") {
            continue;
        }
        let (args, rest) = rest.split_once(')').expect("the end of the arguments");
        let ret = rest.split_once('{').expect("a body").0.trim();
        let ret = ret.strip_prefix("->").unwrap_or("()").trim();
        let args = args
            .split(',')
            .filter(|a| !a.trim().is_empty())
            .map(|a| a.split_once(':').expect("a type").1.trim().to_string())
            .collect();
        found.insert(name.into(), (ret.into(), args));
    }
    found
}

/// `const` differs between the two in places, and no caller can tell.
fn without_const(s: &str) -> String {
    s.replace("*const ", "*mut ")
}

#[test]
fn every_function_is_declared_as_it_is_defined() {
    let (header, source) = (in_header(), in_source());
    assert!(header.len() >= 35, "only found {:?}", header.keys());
    let names = |s: &Signatures| s.keys().cloned().collect::<Vec<_>>();
    assert_eq!(names(&header), names(&source));
    for (name, (ret, args)) in &header {
        let (rust_ret, rust_args) = &source[name];
        assert_eq!(
            without_const(ret),
            without_const(rust_ret),
            "{name} returns"
        );
        let plain = |a: &[String]| a.iter().map(|s| without_const(s)).collect::<Vec<_>>();
        assert_eq!(plain(args), plain(rust_args), "{name} takes");
    }
}

#[test]
fn every_constant_has_its_value() {
    let found: BTreeMap<&str, i32> = HEADER
        .lines()
        .filter_map(|l| l.strip_prefix("#define "))
        .filter_map(|l| {
            let mut words = l.split_whitespace();
            Some((words.next()?, words.next()?.parse().ok()?))
        })
        .collect();
    let want = BTreeMap::from([
        ("FLATS_OK", FLATS_OK),
        ("FLATS_ERR_INVALID_ARGUMENT", FLATS_ERR_INVALID_ARGUMENT),
        ("FLATS_ERR_QUERY", FLATS_ERR_QUERY),
        ("FLATS_ERR_ENGINE", FLATS_ERR_ENGINE),
        ("FLATS_ERR_INTERNAL", FLATS_ERR_INTERNAL),
        ("FLATS_ERR_INTERRUPTED", FLATS_ERR_INTERRUPTED),
        ("FLATS_TYPE_INT", FLATS_TYPE_INT),
        ("FLATS_TYPE_FLOAT", FLATS_TYPE_FLOAT),
        ("FLATS_TYPE_TEXT", FLATS_TYPE_TEXT),
        ("FLATS_TYPE_VECTOR", FLATS_TYPE_VECTOR),
    ]);
    assert_eq!(found, want);
    // A constant added to the source has to join the list above.
    let defined = SOURCE.matches("pub const FLATS_").count();
    assert_eq!(defined, want.len());
}

#[test]
fn flats_param_has_the_headers_layout() {
    let code = header_code();
    let body = code
        .split_once("typedef struct flats_param {")
        .expect("it")
        .1;
    let body = body.split_once('}').expect("its end").0;
    // Lay the header's fields out by the C rules.
    let mut at = 0;
    let mut align = 1;
    let mut found = Vec::new();
    for field in body.split(';').filter(|f| !f.trim().is_empty()) {
        let (ty, name) = declarator(field);
        let size = match from_c(ty).as_str() {
            "i32" => size_of::<i32>(),
            "i64" => size_of::<i64>(),
            "f64" => size_of::<f64>(),
            "usize" => size_of::<usize>(),
            pointer if pointer.starts_with('*') => size_of::<*const u8>(),
            other => panic!("no size for {other}"),
        };
        at = usize::next_multiple_of(at, size);
        found.push((name.to_string(), at));
        at += size;
        align = align.max(size);
    }
    // `type` is a keyword in Rust, where the field is `kind`.
    let want = [
        ("type", offset_of!(flats_param, kind)),
        ("int_value", offset_of!(flats_param, int_value)),
        ("float_value", offset_of!(flats_param, float_value)),
        ("text", offset_of!(flats_param, text)),
        ("text_len", offset_of!(flats_param, text_len)),
        ("vector", offset_of!(flats_param, vector)),
        ("vector_len", offset_of!(flats_param, vector_len)),
    ];
    assert_eq!(found, want.map(|(n, o)| (n.to_string(), o)));
    assert_eq!(at.next_multiple_of(align), size_of::<flats_param>());
    assert_eq!(align, align_of::<flats_param>());
}
