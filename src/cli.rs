use std::fmt;
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Tlm,
    Analytical,
}

impl fmt::Display for Mode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Tlm => "tlm",
            Self::Analytical => "analytical",
        })
    }
}

#[derive(Debug)]
pub struct Arguments {
    pub case_path: PathBuf,
    pub group: Option<String>,
    pub mode: Mode,
    pub result_directory: Option<PathBuf>,
    pub show_logs: bool,
}

impl Arguments {
    pub fn parse(program: &str, arguments: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut case_path = None;
        let mut group = None;
        let mut mode = Mode::Tlm;
        let mut result_directory = None;
        let mut show_logs = false;
        for argument in arguments {
            if argument == "--show-logs" {
                show_logs = true;
                continue;
            }
            let (name, value) = argument
                .split_once('=')
                .ok_or_else(|| format!("Invalid argument {argument:?}, expected --name=value"))?;
            if value.is_empty() {
                return Err(format!("{name} requires a value"));
            }
            match name {
                "--case" => case_path = Some(PathBuf::from(value)),
                "--group" => group = Some(value.to_owned()),
                "--mode" => {
                    mode = match value {
                        "tlm" => Mode::Tlm,
                        "analytical" => Mode::Analytical,
                        _ => return Err(format!("Invalid mode {value:?}, use tlm or analytical")),
                    };
                }
                "--result-dir" => result_directory = Some(PathBuf::from(value)),
                "--show-logs" => {
                    show_logs = value.parse().map_err(|_| {
                        format!("Invalid --show-logs value {value:?}, use true or false")
                    })?;
                }
                _ => return Err(format!("Unknown option {name:?}")),
            }
        }
        let case_path = case_path.ok_or_else(|| {
            format!(
                "Usage: {program} --case=<case.json> [--group=<id>] [--mode=<tlm|analytical>] [--result-dir=<path> [--show-logs[=true|false]]]"
            )
        })?;
        if show_logs && result_directory.is_none() {
            return Err("--show-logs requires --result-dir".into());
        }
        Ok(Self {
            case_path,
            group,
            mode,
            result_directory,
            show_logs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Arguments, String> {
        Arguments::parse("tlm_sim", args.iter().map(|arg| (*arg).to_owned()))
    }

    #[test]
    fn case_is_required_and_legacy_arguments_are_rejected() {
        assert!(parse(&[]).is_err());
        for option in [
            "--hardware=h",
            "--layer-group=g",
            "--lp-sm=m",
            "--pass-info=p",
            "--pass-mode=internal",
            "--stats-window=10",
            "--log-dir=./logs",
            "--log-level=full",
            "h",
        ] {
            assert!(parse(&["--case=model.json", option]).is_err(), "{option}");
        }
    }

    #[test]
    fn optional_arguments_select_a_group_mode_and_result_directory() {
        let defaults = parse(&["--case=model.json"]).unwrap();
        assert_eq!(defaults.case_path, PathBuf::from("model.json"));
        assert_eq!(defaults.group, None);
        assert_eq!(defaults.mode, Mode::Tlm);
        assert_eq!(defaults.result_directory, None);
        assert!(!defaults.show_logs);

        let selected = parse(&[
            "--case=model.json",
            "--group=A",
            "--mode=analytical",
            "--result-dir=./results",
        ])
        .unwrap();
        assert_eq!(selected.group.as_deref(), Some("A"));
        assert_eq!(selected.mode, Mode::Analytical);
        assert_eq!(selected.result_directory, Some(PathBuf::from("./results")));
        assert!(!selected.show_logs);
        assert!(parse(&["--case=model.json", "--result-dir="]).is_err());
    }

    #[test]
    fn enabling_logs_requires_a_result_directory() {
        for option in ["--show-logs", "--show-logs=true"] {
            assert!(parse(&["--case=model.json", option]).is_err());
            let selected = parse(&["--case=model.json", "--result-dir=results", option]).unwrap();
            assert!(selected.show_logs);
        }
        let off = parse(&[
            "--case=model.json",
            "--result-dir=results",
            "--show-logs=false",
        ])
        .unwrap();
        assert!(!off.show_logs);
        assert!(
            parse(&[
                "--case=model.json",
                "--result-dir=results",
                "--show-logs=yes"
            ])
            .is_err()
        );
    }
}
