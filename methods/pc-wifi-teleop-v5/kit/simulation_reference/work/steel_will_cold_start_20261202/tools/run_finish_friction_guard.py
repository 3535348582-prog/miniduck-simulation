"""Check the original precision brake in both friction hypotheses."""

from copy import copy
from unittest.mock import patch

import miniduck_precision_wave as precision
import run_support_recovery


def with_friction_confirmation(factory, ratios=(.90,)):
    import evaluate as ev

    def create(*args, **kwargs):
        guard = factory(*args, **kwargs)
        predict = guard.predict_stop

        class FrictionConfirmed(guard):
            def predict_stop(self, *args, **kwargs):
                events = []
                with patch.object(self, "event", lambda *a, **k: events.append((a, k))):
                    if not predict(self, *args, **kwargs):
                        return False
                model = ev.A.model
                memo = getattr(self, "_terminal_friction_models", None)
                if memo is None or memo[0] is not model:
                    hypotheses = tuple(copy(model) for _ in ratios)
                    for hypothesis, ratio in zip(hypotheses, ratios):
                        for geom in set(ev.A.feet) | set(ev.A.ground):
                            hypothesis.geom_friction[geom, 0] *= ratio
                    memo = self._terminal_friction_models = (model, hypotheses)
                # The route pilot calls the guard on itself to share its live
                # actor and brake state, even though it does not inherit it.
                for hypothesis in memo[1]:
                    with patch.object(ev.A, "model", hypothesis), patch.object(self, "event", lambda *a, **k: None):
                        if not predict(self, *args, **kwargs):
                            return False
                for event, fields in events:
                    self.event(*event, **fields, friction_hypotheses=[1., *ratios])
                return True

        return FrictionConfirmed

    return create


def main():
    original = precision.line_guard

    def confirmed(*args, **kwargs):
        return with_friction_confirmation(original(*args, **kwargs))

    with patch.object(precision, "line_guard", confirmed):
        run_support_recovery.main()


if __name__ == "__main__":
    main()
