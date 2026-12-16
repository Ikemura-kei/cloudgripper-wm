import yaml
import numpy as np
from sklearn.preprocessing import PolynomialFeatures

class _FullRankFit:
    """y as a polynomial of x by least squares at full rank, x scaled to -1..1 for the fit (numpy's Polynomial.fit).
    `predict` takes PolynomialFeatures' rows, as LinearRegression did (column 1 is x itself).
    Not sklearn's LinearRegression: in pixel units the degree-4 design matrix has singular values down to 5e-11 of
    the largest, and scikit-learn 1.9 solves with cond=tol (1e-6), which keeps 2 of the 4: a different curve, 3 to 7 mm
    off away from the image centre (4 mm rms on the calibration points themselves). 2026-12-16: the eval's script
    environment had resolved to 1.9.1 on 2026-12-13 (every other one to 1.7.2, which solved at full rank), so every
    object in the eval was placed up to 7 mm from where it lay: pushes that stopped at the cube, tips that came down
    on the pan. The same curve as 1.7.2's on every pixel (tests/test_coordinate_converter.py)."""

    def __init__(self, x, y, degree):
        self.poly = np.polynomial.Polynomial.fit(np.ravel(x).astype(float), np.ravel(y).astype(float), degree)

    def predict(self, x_poly):
        return self.poly(np.asarray(x_poly, float)[:, 1])[:, None]


class CoordinateConverter:
    def __init__(self, filepath):
        self.px_Y_model = None
        self.py_X_model = None
        self.Y_px_model = None
        self.X_py_model = None
        self.data_dict = self._yaml_to_dict(filepath)
        self._fit_data()

    def _yaml_to_dict(self, yaml_file_path):
        # Load data from the YAML file
        with open(yaml_file_path, 'r') as file:
            data = yaml.load(file, Loader=yaml.SafeLoader)
        
        data_dict = {}
        for key, values in data.items():
            formatted_key = tuple(map(int, key.strip('()').split(',')))
            # Since the values are already lists, we convert them directly to tuples
            formatted_values = tuple(map(float, values))
            data_dict[formatted_key] = formatted_values
    
        return data_dict

    def _fit_data(self):
        px_values = []
        py_values = []
        X_values = []
        Y_values = []

        for key, value in self.data_dict.items():
            px, py = key
            X, Y = value
            px_values.append(px)
            py_values.append(py)
            X_values.append(X)
            Y_values.append(Y)

        px_values = np.array(px_values).reshape(-1, 1)
        py_values = np.array(py_values).reshape(-1, 1)
        X_values = np.array(X_values).reshape(-1, 1)
        Y_values = np.array(Y_values).reshape(-1, 1)

        # Fit px to Y and Y to px
        self.px_Y_model = self._polynomial_regression(px_values, Y_values)
        self.Y_px_model = self._polynomial_regression(Y_values, px_values)

        # Fit py to X and X to py
        self.py_X_model = self._polynomial_regression(py_values, X_values)
        self.X_py_model = self._polynomial_regression(X_values, py_values)

    def _polynomial_regression(self, x, y, degree=4):
        poly_features = PolynomialFeatures(degree=degree)
        poly_features.fit(x)
        model = _FullRankFit(x, y, degree)
        # a fit that misses its own calibration points is not used (see _FullRankFit); the forward fits are in
        # robot units (a 0-1 range, 140 mm), the inverse ones in pixels (about 2 a mm)
        rms = float(np.sqrt(np.mean((model.predict(poly_features.transform(x)) - y) ** 2)))
        if rms > (0.01 if np.abs(y).max() <= 2 else 3.0):
            raise RuntimeError(f"camera-to-robot fit misses its calibration points (rms {rms:.4g}): not used")
        return {"poly_features": poly_features, "model": model}

    def px_py_to_x_y(self, px, py):
        px = np.array([[px]])
        py = np.array([[py]])

        y_poly = self.px_Y_model["poly_features"].transform(px)
        Y = self.px_Y_model["model"].predict(y_poly)[0][0]

        x_poly = self.py_X_model["poly_features"].transform(py)
        X = self.py_X_model["model"].predict(x_poly)[0][0]

        return X, Y
    
    def x_y_to_px_py(self, X, Y):
        X = np.array([[X]])
        Y = np.array([[Y]])

        y_poly = self.Y_px_model["poly_features"].transform(Y)
        px = self.Y_px_model["model"].predict(y_poly)[0][0]

        x_poly = self.X_py_model["poly_features"].transform(X)
        py = self.X_py_model["model"].predict(x_poly)[0][0]

        # Clipping the values to ensure they are within valid pixel boundaries
        px = max(0, min(639, int(round(px))))  # Assuming 1920 as max x-resolution
        py = max(0, min(479, int(round(py))))   # Assuming 480 as max y-resolution
        
        return int(round(px)), int(round(py))