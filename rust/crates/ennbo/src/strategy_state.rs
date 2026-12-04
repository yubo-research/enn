use crate::config::InitStrategy;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct InitStrategyState {
    pub strategy_type: InitStrategy,
    pub num_init: usize,
    pub completed: usize,
}

impl InitStrategyState {
    pub fn new(strategy_type: InitStrategy, num_init: usize) -> Self {
        Self {
            strategy_type,
            num_init,
            completed: 0,
        }
    }
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct TurboStrategyState;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum Strategy {
    Init(InitStrategyState),
    Turbo(TurboStrategyState),
    Hybrid {
        init: InitStrategyState,
        turbo: TurboStrategyState,
        in_init: bool,
    },
}
