import numpy as np
import pandas as pd

def main(out_csv: str = "synthetic_doe.csv", n: int = 64, seed: int = 0):
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0, 1, n)
    x2 = rng.uniform(0, 1, n)
    x3 = rng.uniform(0, 1, n)
    cat = rng.choice(["low", "high"], size=n)
    # coded
    xc1 = 2*x1-1; xc2 = 2*x2-1; xc3 = 2*x3-1
    y = 1.0 + 2.0*xc1 - 1.0*xc2 + 0.8*xc1*xc2 + 0.6*xc3**2 + rng.normal(0, 0.15 + 0.2*np.abs(xc1), n)
    y += np.where(cat=="high", 0.3, -0.1)
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "cat": cat, "y": y})
    df.to_csv(out_csv, index=False)
    print("wrote", out_csv)

if __name__ == "__main__":
    main()
