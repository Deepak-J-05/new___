import numpy as np
from sklearn.ensemble import RandomForestClassifier

class RiskPredictor:
    def __init__(self):
        # In reality, this would load a pretrained model
        self.model = RandomForestClassifier(n_estimators=100)
        self._is_trained = False
        
    def train_mock(self):
        # Generate some mock data [dist_road, dist_village, prior_encroachment]
        X = np.random.rand(100, 3) * [5000, 5000, 1.0] 
        # Risk is higher if closer to road/village and higher prior encroachment
        y = ((X[:, 0] < 2000) & (X[:, 1] < 2000) & (X[:, 2] > 0.5)).astype(int)
        
        # Make it a bit probabilistic
        noise = np.random.choice([0, 1], size=100, p=[0.9, 0.1])
        y = np.clip(y + noise, 0, 1)
        
        self.model.fit(X, y)
        self._is_trained = True
        
    def predict_risk(self, dist_road, dist_village, prior_encroachment):
        if not self._is_trained:
            self.train_mock()
            
        features = np.array([[dist_road, dist_village, prior_encroachment]])
        return self.model.predict_proba(features)[0][1] # Return probability of positive risk

def get_risk_predictor():
    rp = RiskPredictor()
    rp.train_mock()
    return rp
