use std::fmt;

use kestrel_cuda::CudaError;

/// Errors of the engine and models.
#[derive(Debug, Clone)]
pub enum Error {
    Cuda(CudaError),
    Config(String),
    Io(String),
    Numerics(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Cuda(e) => write!(f, "{e}"),
            Error::Config(s) => write!(f, "config: {s}"),
            Error::Io(s) => write!(f, "io: {s}"),
            Error::Numerics(s) => write!(f, "numerics: {s}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<CudaError> for Error {
    fn from(e: CudaError) -> Self {
        Error::Cuda(e)
    }
}

impl From<String> for Error {
    fn from(s: String) -> Self {
        Error::Config(s)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e.to_string())
    }
}
