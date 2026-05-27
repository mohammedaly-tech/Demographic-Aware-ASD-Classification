import numpy as np
from scipy.stats import ttest_rel
from scipy.stats import shapiro

def statistical_analysis(proposed, baseline):

    differences = np.array(proposed) - np.array(baseline)

    normality_test = shapiro(differences)

    t_stat, p_value = ttest_rel(proposed, baseline)

    confidence_interval = (
        1.96 * np.std(proposed) / np.sqrt(len(proposed))
    )

    return {
        'normality_p': normality_test.pvalue,
        'p_value': p_value,
        'confidence_interval': confidence_interval
    }