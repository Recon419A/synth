#[derive(Clone, Debug)]
pub struct ConnectionGene {
    pub innovation: u32,
    pub from_node: u32,
    pub to_node: u32,
    pub weight: f32,
    pub enabled: bool,
}
