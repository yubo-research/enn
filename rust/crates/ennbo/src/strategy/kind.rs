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

impl Strategy {
    pub fn init(strategy_type: InitStrategy, num_init: usize) -> Self {
        Strategy::Init(InitStrategyState::new(strategy_type, num_init))
    }

    pub fn turbo() -> Self {
        Strategy::Turbo(TurboStrategyState)
    }

    pub fn hybrid(init_strategy: InitStrategy, num_init: usize) -> Self {
        Strategy::Hybrid {
            init: InitStrategyState::new(init_strategy, num_init),
            turbo: TurboStrategyState,
            in_init: true,
        }
    }
}
