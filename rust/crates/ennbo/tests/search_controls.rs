#[test]
fn search_controls_round_trip_and_unused_counters_are_zero() {
    let initial = ennbo::leaf_coefficient();
    ennbo::set_leaf_coefficient(3.0);
    assert_eq!(ennbo::leaf_coefficient(), 3.0);
    ennbo::set_leaf_coefficient(initial);
    let initial = ennbo::exact_fallback();
    ennbo::set_exact_fallback(!initial);
    assert_ne!(ennbo::exact_fallback(), initial);
    ennbo::set_exact_fallback(initial);
    let totals = ennbo::take_walk_totals();
    assert_eq!((totals.f32_walks, totals.f64_walks), (0, 0));
}
