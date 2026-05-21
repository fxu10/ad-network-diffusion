import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress, t, norm
from math import atanh, pow
from numpy import tanh

# Compute SSE
def SSE(x, y):
    return np.sum((y-x)**2)

# Function to compute performance metrics
def compute_performance(x, y, norm=True):
    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    if norm:
        SSE_val = SSE(x/np.max(x), y/np.max(y))
    else:
        SSE_val = SSE(x, y)
        
    return {'slope':slope, 'int':intercept, 'pearsonr':r_value, 'p_val':p_value, 'std_err':std_err, 'SSE':SSE_val}

def plot_diffusion_comparison(HC_avg_pet, HC_time, HC_optim_x_t,
                              MCI_avg_pet, MCI_time, MCI_optim_x_t,
                              AD_avg_pet, AD_time, AD_optim_x_t,
                              title_property='(baseline)'):
                              
    f, (ax1, ax2, ax3) = plt.subplots(1, 3, sharey=False, figsize=[15,5], dpi=600)
    ax1.scatter(HC_optim_x_t/np.max(HC_optim_x_t), HC_avg_pet/np.max(HC_avg_pet), color='C2')
    ax1.set_title('HC ' + title_property + ', r=' + str(compute_performance(HC_optim_x_t, HC_avg_pet)['pearsonr'])[0:4], y=1.02, fontsize=20)
    ax1.set_ylabel('Ground truth PET \n distribution (normed)', fontsize=18, labelpad=10)
    ax1.set_xlim(np.min(np.concatenate((HC_optim_x_t/np.max(HC_optim_x_t), HC_avg_pet/np.max(HC_avg_pet))))-0.02, 
                 np.max(np.concatenate((HC_optim_x_t/np.max(HC_optim_x_t), HC_avg_pet/np.max(HC_avg_pet))))+0.02)
    ax1.set_ylim(np.min(np.concatenate((HC_optim_x_t/np.max(HC_optim_x_t), HC_avg_pet/np.max(HC_avg_pet))))-0.02, 
                 np.max(np.concatenate((HC_optim_x_t/np.max(HC_optim_x_t), HC_avg_pet/np.max(HC_avg_pet))))+0.02)
    HC_slope = compute_performance(HC_optim_x_t/np.max(HC_optim_x_t),  HC_avg_pet/np.max(HC_avg_pet))['slope']
    HC_int = compute_performance(HC_optim_x_t/np.max(HC_optim_x_t),  HC_avg_pet/np.max(HC_avg_pet))['int']
    HC_linrange = np.linspace((HC_optim_x_t/np.max(HC_optim_x_t)).min()-0.05, (HC_optim_x_t/np.max(HC_optim_x_t)).max()+0.05, 100)
    ax1.plot(HC_linrange, HC_linrange*HC_slope+HC_int, linestyle='dashed', color='green')
    
    ax2.scatter(MCI_optim_x_t/np.max(MCI_optim_x_t), MCI_avg_pet/np.max(MCI_avg_pet), color='C1')
    ax2.set_title('MCI ' + title_property + ', r=' + str(compute_performance(MCI_optim_x_t, MCI_avg_pet)['pearsonr'])[0:4], y=1.02, fontsize=20)
    ax2.set_xlabel('Predicted PET distribution (normed)', fontsize=18, labelpad=10)
    #ax2.set_ylabel('Ground truth PET distribution (max normed)')
    ax2.set_xlim(np.min(np.concatenate((MCI_optim_x_t/np.max(MCI_optim_x_t), MCI_avg_pet/np.max(MCI_avg_pet))))-0.02, 
                 np.max(np.concatenate((MCI_optim_x_t/np.max(MCI_optim_x_t), MCI_avg_pet/np.max(MCI_avg_pet))))+0.02)
    ax2.set_ylim(np.min(np.concatenate((MCI_optim_x_t/np.max(MCI_optim_x_t), MCI_avg_pet/np.max(MCI_avg_pet))))-0.02, 
                 np.max(np.concatenate((MCI_optim_x_t/np.max(MCI_optim_x_t), MCI_avg_pet/np.max(MCI_avg_pet))))+0.02)
    MCI_slope = compute_performance(MCI_optim_x_t/np.max(MCI_optim_x_t),  MCI_avg_pet/np.max(MCI_avg_pet))['slope']
    MCI_int = compute_performance(MCI_optim_x_t/np.max(MCI_optim_x_t),  MCI_avg_pet/np.max(MCI_avg_pet))['int']
    MCI_linrange = np.linspace((MCI_optim_x_t/np.max(MCI_optim_x_t)).min()-0.05, (MCI_avg_pet/np.max(MCI_avg_pet)).max()+0.05, 100)
    ax2.plot(MCI_linrange, MCI_linrange*MCI_slope+MCI_int, linestyle='dashed', color='orange')
    
    ax3.scatter(AD_optim_x_t/np.max(AD_optim_x_t), AD_avg_pet/np.max(AD_avg_pet), color='C0')
    ax3.set_title('AD ' + title_property + ', r=' + str(compute_performance(AD_optim_x_t, AD_avg_pet)['pearsonr'])[0:4], y=1.02, fontsize=20)
    #ax3.set_xlabel('Predicted PET distribution (max normed)')
    #ax3.set_ylabel('Ground truth PET distribution (max normed)')
    ax3.set_xlim(np.min(np.concatenate((AD_optim_x_t/np.max(AD_optim_x_t), AD_avg_pet/np.max(AD_avg_pet))))-0.02, 
                 np.max(np.concatenate((AD_optim_x_t/np.max(AD_optim_x_t), AD_avg_pet/np.max(AD_avg_pet))))+0.02)
    ax3.set_ylim(np.min(np.concatenate((AD_optim_x_t/np.max(AD_optim_x_t), AD_avg_pet/np.max(AD_avg_pet))))-0.02, 
                 np.max(np.concatenate((AD_optim_x_t/np.max(AD_optim_x_t), AD_avg_pet/np.max(AD_avg_pet))))+0.02)
    AD_slope = compute_performance(AD_optim_x_t/np.max(AD_optim_x_t),  AD_avg_pet/np.max(AD_avg_pet))['slope']
    AD_int = compute_performance(AD_optim_x_t/np.max(AD_optim_x_t),  AD_avg_pet/np.max(AD_avg_pet))['int']
    AD_linrange = np.linspace((AD_optim_x_t/np.max(AD_optim_x_t)).min()-0.1, (AD_avg_pet/np.max(AD_avg_pet)).max()+0.05, 100)
    ax3.plot(AD_linrange, AD_linrange*AD_slope+AD_int, linestyle='dashed', color='blue')

    ax1.tick_params(axis='both', labelsize=14)
    ax2.tick_params(axis='both', labelsize=14)
    ax3.tick_params(axis='both', labelsize=14)
    
    plt.tight_layout()

# The code is from Philipp Singer's implementation from the CorrelationStats script: https://github.com/psinger/CorrelationStats/blob/master/corrstats.py
def dependent_corr(xy, xz, yz, n, twotailed=True, conf_level=0.95, method='steiger'):
    """
    Calculates the statistic significance between two dependent correlation coefficients
    @param xy: correlation coefficient between x and y
    @param xz: correlation coefficient between x and z
    @param yz: correlation coefficient between y and z
    @param n: number of elements in x, y and z
    @param twotailed: whether to calculate a one or two tailed test, only works for 'steiger' method
    @param conf_level: confidence level, only works for 'zou' method
    @param method: defines the method uses, 'steiger' or 'zou'
    @return: t and p-val
    """
    if method == 'steiger':
        d = xy - xz
        determin = 1 - xy * xy - xz * xz - yz * yz + 2 * xy * xz * yz
        av = (xy + xz)/2
        cube = (1 - yz) * (1 - yz) * (1 - yz)

        t2 = d * np.sqrt((n - 1) * (1 + yz)/(((2 * (n - 1)/(n - 3)) * determin + av * av * cube)))
        p = 1 - t.cdf(abs(t2), n - 3)

        if twotailed:
            p *= 2

        return t2, p
    elif method == 'zou':
        L1 = rz_ci(xy, n, conf_level=conf_level)[0]
        U1 = rz_ci(xy, n, conf_level=conf_level)[1]
        L2 = rz_ci(xz, n, conf_level=conf_level)[0]
        U2 = rz_ci(xz, n, conf_level=conf_level)[1]
        rho_r12_r13 = rho_rxy_rxz(xy, xz, yz)
        lower = xy - xz - pow((pow((xy - L1), 2) + pow((U2 - xz), 2) - 2 * rho_r12_r13 * (xy - L1) * (U2 - xz)), 0.5)
        upper = xy - xz + pow((pow((U1 - xy), 2) + pow((xz - L2), 2) - 2 * rho_r12_r13 * (U1 - xy) * (xz - L2)), 0.5)
        return lower, upper
    else:
        raise Exception('Wrong method!')