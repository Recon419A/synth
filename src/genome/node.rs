#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NodeKind {
    Input,
    Output,
    Hidden,
    Bias,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Activation {
    Identity,
    ReLU,
    Sigmoid,
    Tanh,
}

impl Activation {
    pub fn apply(self, x: f32) -> f32 {
        match self {
            Activation::Identity => x,
            Activation::ReLU => x.max(0.0),
            Activation::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            Activation::Tanh => x.tanh(),
        }
    }

    pub fn derivative(self, pre: f32, post: f32) -> f32 {
        let _ = pre;
        match self {
            Activation::Identity => 1.0,
            Activation::ReLU => {
                if pre > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Activation::Sigmoid => post * (1.0 - post),
            Activation::Tanh => 1.0 - post * post,
        }
    }
}

/// Per-node fan-in parameters for patch-matcher nodes. When `Some`, the
/// node's pre-activation is `bias + Σ weights[k] * input[indices[k]]`
/// (indices reference the input layer directly) and the node MUST NOT
/// have any incoming `ConnectionGene`.
#[derive(Clone, Debug)]
pub struct PatchParams {
    pub indices: Vec<u32>,
    pub weights: Vec<f32>,
    pub bias: f32,
}

#[derive(Clone, Debug)]
pub struct NodeGene {
    pub id: u32,
    pub kind: NodeKind,
    pub activation: Activation,
    /// `Some` for patch-matcher hidden nodes; `None` for scalar nodes.
    pub patch: Option<PatchParams>,
}
