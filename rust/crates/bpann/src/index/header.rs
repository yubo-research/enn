#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct IndexHeader {
    pub num_dim: usize,
    pub indexed_rows: usize,
    pub root_page_id: u32,
    pub leaf_capacity: usize,
    pub skip_neighbors: usize,
}
