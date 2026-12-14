import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def sample_df():
    rng = np.random.default_rng(42)
    n = 120
    df = pd.DataFrame(
        {
            "CustomerID": np.arange(1, n + 1),
            "Age": rng.integers(18, 70, size=n),
            "Gender": rng.choice(["Male", "Female"], size=n),
            "Income": rng.integers(20000, 120000, size=n),
            "CampaignChannel": rng.choice(["Email", "Social Media", "SEO", "PPC"], size=n),
            "CampaignType": rng.choice(["Awareness", "Retention", "Conversion"], size=n),
            "AdSpend": rng.uniform(100, 10000, size=n),
            "ClickThroughRate": rng.uniform(0.01, 0.4, size=n),
            "ConversionRate": rng.uniform(0.01, 0.3, size=n),
            "WebsiteVisits": rng.integers(0, 50, size=n),
            "PagesPerVisit": rng.uniform(1, 10, size=n),
            "TimeOnSite": rng.uniform(0.1, 15, size=n),
            "SocialShares": rng.integers(0, 100, size=n),
            "EmailOpens": rng.integers(0, 20, size=n),
            "EmailClicks": rng.integers(0, 20, size=n),
            "PreviousPurchases": rng.integers(0, 10, size=n),
            "LoyaltyPoints": rng.integers(0, 5000, size=n),
            "AdvertisingPlatform": rng.choice(["IsConfid", "Other"], size=n),
            "AdvertisingTool": rng.choice(["ToolConfid", "ToolB"], size=n),
            "Conversion": rng.integers(0, 2, size=n),
        }
    )
    return df


@pytest.fixture
def minimal_df():
    return pd.DataFrame(
        {
            "Age": [25, 40, 35, 50],
            "Gender": ["Male", "Female", "Female", "Male"],
            "Income": [30000, 50000, 45000, 70000],
            "CampaignChannel": ["Email", "SEO", "PPC", "Email"],
            "CampaignType": ["Awareness", "Retention", "Conversion", "Awareness"],
            "AdSpend": [100.0, 200.0, 150.0, 300.0],
            "ClickThroughRate": [0.1, 0.2, 0.15, 0.05],
            "ConversionRate": [0.05, 0.1, 0.08, 0.02],
            "WebsiteVisits": [5, 10, 7, 2],
            "PagesPerVisit": [2.0, 3.0, 2.5, 1.5],
            "TimeOnSite": [3.0, 5.0, 4.0, 1.0],
            "SocialShares": [1, 2, 3, 0],
            "EmailOpens": [2, 4, 3, 1],
            "EmailClicks": [1, 2, 1, 0],
            "PreviousPurchases": [0, 1, 2, 0],
            "LoyaltyPoints": [10, 20, 30, 5],
            "Conversion": [0, 1, 1, 0],
        }
    )
