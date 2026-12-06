# Security Policy

This is a scientific simulation library with no network services, authentication or
stored user data. The Streamlit app runs locally and only reads its own widgets and
the result files shipped in the repository. Configuration files are parsed with
`yaml.safe_load`; results are written as CSV, JSON and HDF5.

If you still find a security problem (for example, unsafe deserialisation of config
or HDF5 files, or a vulnerable pinned dependency), please report it privately through
the repository's
[private vulnerability reporting](https://github.com/CommonCapital/EUV-Stage-Simulator/security/advisories/new)
rather than a public issue. Expect an acknowledgement within a week.

Supported version: the latest release on the default branch.
