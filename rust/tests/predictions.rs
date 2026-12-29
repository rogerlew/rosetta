use rosetta_soil::{InputError, Model, Prediction, REPLICAS};

const SOIL: [f64; 6] = [45.0, 35.0, 20.0, 1.45, 0.26, 0.13];

#[test]
fn matches_python_hydraulic_properties() {
    // Reference Rosetta(model_no).predict(..., True, True), revision 1c22335.
    let expected = [
        (
            Model::H2,
            [
                0.08813819523701402,
                0.39822412595693213,
                0.008485314744924408,
                1.3937248893831298,
                12.244374325715857,
                0.1341260396070187,
                0.2557699524001762,
            ],
        ),
        (
            Model::H3,
            [
                0.08483115264178565,
                0.3937930854917945,
                0.008722688765033827,
                1.395122369483862,
                14.975089304545348,
                0.12985017473983151,
                0.2486585318708737,
            ],
        ),
        (
            Model::H4,
            [
                0.07988900626514156,
                0.39017292096788647,
                0.010818858138028655,
                1.3518793184815816,
                18.436810659941663,
                0.13163704236163437,
                0.2517581806630531,
            ],
        ),
        (
            Model::H5,
            [
                0.0667385403231465,
                0.3959071264687967,
                0.010915188824361207,
                1.333552323189426,
                20.611904868077364,
                0.12682430618987284,
                0.25245034816966,
            ],
        ),
    ];
    for (index, (model, values)) in expected.into_iter().enumerate() {
        let sample = &SOIL[..index + 3];
        let p = model.predict(sample).unwrap();
        for (actual, target) in [p.theta_r, p.theta_s, p.alpha, p.npar, p.ks, p.wp, p.fc]
            .into_iter()
            .zip(values)
        {
            assert!(
                (actual - target).abs() < 1e-11,
                "{model:?}: {actual} vs {target}"
            );
        }
        assert_eq!(model.replicas(sample).unwrap().len(), REPLICAS);
        assert_eq!(
            p,
            Prediction::from_mean(model.summary(sample).unwrap().mean)
        );
    }
}

#[test]
fn population_moments_in_network_units() {
    let stats = Model::H3.summary(&SOIL[..4]).unwrap();
    assert!((stats.mean[4] - 14.97508930454535_f64.log10()).abs() < 1e-12);
    assert!((stats.std[0] - 0.009180985265147329).abs() < 1e-12);
    assert!((stats.cov[0][4] + 0.00019872837248932328).abs() < 1e-12);
    assert!((stats.skew[0] + 5.391328244717023).abs() < 1e-11);
    assert!((stats.kurtosis_excess[0] - 48.58417282428941).abs() < 1e-10);
}

#[test]
fn validation_and_batch_order() {
    let rows = [
        [99., 0., 0.],
        [40., 30., 10.],
        [0., 101., 0.],
        [f64::NAN, 50., 50.],
    ];
    let results = Model::H2.predict_batch(&rows);
    assert_eq!(results[0].unwrap(), Model::H2.predict(&rows[0]).unwrap());
    assert_eq!(results[1], Err(InputError::TextureSum));
    assert_eq!(results[2].unwrap(), Model::H2.predict(&rows[2]).unwrap());
    assert_eq!(results[3], Err(InputError::Range { index: 0 }));
    assert_eq!(
        Model::H3.predict(&rows[0]),
        Err(InputError::Width {
            expected: 4,
            actual: 3
        })
    );
    for index in 0..6 {
        let mut bad = SOIL;
        bad[index] = [102., 102., 102., 5.01, 1.01, 1.01][index];
        assert_eq!(Model::H5.predict(&bad), Err(InputError::Range { index }));
        bad[index] = -0.01;
        assert_eq!(Model::H5.predict(&bad), Err(InputError::Range { index }));
    }
}
