import pandas as pd
import pytest
from scripts.r24_beta import coefficients, factors


def test_spread_neutral_and_unit_legs():
    pool = pd.DataFrame(dict(month=[1]*4,sector=list("aabb"),new_profit=[1,2,3,4],
                             new_book=[1,2,3,4],mv=[10]*4,gain=[.1,.2,-.4,-.1]))
    assert factors(pool).value.iloc[0]==pytest.approx(.2)
    pool.loc[:1,"gain"] += .15
    assert factors(pool).value.iloc[0]==pytest.approx(.2)


def test_value_loading_controls_market():
    z = pd.DataFrame(dict(market=[1,2,1,0],value=[2,1,0,1]))
    z["portfolio"] = .2+z.market*.7+z.value*.3
    assert coefficients(z).portfolio==pytest.approx(.3)
    with pytest.raises(ValueError):
        coefficients(z.assign(value=z.market))
