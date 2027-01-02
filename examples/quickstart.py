"""Minimal end-to-end quickstart example for cssem (cssempy)."""

import cssem


def main() -> None:
    survey = cssem.simulate_states(n=150, seed=1)

    model = cssem.specify_measurement(
        A=cssem.ordinal("a1", "a2", "a3", "a4"),
        B=cssem.ordinal("b1", "b2", "b3", "b4"),
        folds=3,
    )
    fit = cssem.fit_states(model, survey, seed=1, iterations=40, diagnostics=False)
    print(fit)
    print(cssem.sample_accounting(fit).summary[["target", "n_complete", "n_partial", "n_prior_only"]])

    structure = cssem.specify_structure("B ~ linear(A)", order=["A", "B"])
    assoc = cssem.associate(fit, structure, structural_repeats=1, eiv_bootstrap=99, seed=2)
    print(cssem.effect_ledger(assoc))
    print("\nSupported envelope:")
    print(cssem.supported_envelope())


if __name__ == "__main__":
    main()
