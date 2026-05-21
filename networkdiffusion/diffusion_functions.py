import numpy as np
import scipy
from scipy.sparse.csgraph import laplacian
from scipy.linalg import expm
from networkdiffusion.utils import SSE, compute_performance

def heat_diffeq_fdm(x_t_fdm, i, t, H, B, t_step, eq_type='orig', normalize_dist='true', alpha=None, node_info=None, lambda_param=None):
    # Iterate using finite difference method based on the function type specified
    if eq_type == 'orig':
        x_t_fdm_next = x_t_fdm[(i+1)-1] - B * np.matmul(H, x_t_fdm[(i+1)-1]) * t_step

    if eq_type == 'roi_prop':
        x_t_fdm_next = x_t_fdm[(i+1)-1] - B * np.matmul(H, x_t_fdm[(i+1)-1]) * t_step + alpha * node_info * t_step

    if eq_type == 'kinetic_x0': 
        x_t_fdm_next = x_t_fdm[(i+1)-1] - B * np.matmul(H, x_t_fdm[(i+1)-1]) * t_step + alpha * t/lambda_param * np.exp(-t/lambda_param) * x_t_fdm[0] * t_step

    if eq_type == 'kinetic_xall': 
        x_t_fdm_next = x_t_fdm[(i+1)-1] - B * np.matmul(H, x_t_fdm[(i+1)-1]) * t_step + alpha * t/lambda_param * np.exp(-t/lambda_param) * x_t_fdm[(i+1)-1] * t_step

    # This uses node-level information to weight each node's Lambda parameter for the first-order kinetic gamma equation
    if eq_type == 'kinetic_weighted': 
        #print('weighted_kinetic')
        x_t_fdm_next = x_t_fdm[(i+1)-1] - B * np.matmul(H, x_t_fdm[(i+1)-1]) * t_step + alpha * t/(lambda_param*node_info) * np.exp(-t/(lambda_param*node_info)) * x_t_fdm[(i+1)-1] * t_step

    
    if normalize_dist:
        x_t_fdm_next = x_t_fdm_next/np.max(x_t_fdm_next)
    return x_t_fdm_next



# Optimize across seed regions using finite difference method
def optimize_spread_fdm(subj_net, 
                        subj_pet_vec, 
                        seeds=range(83), # Set seed IDs using atlas length
                        B=0.0025, 
                        t_iter=300, 
                        t_step=5, 
                        optim_metric='SSE', 
                        normalize_net=False,
                        normalize_dist=True,
                        func_type='orig',
                        alpha=None, # This is only for if we want to add a node level information
                        node_info=None, # This is only for if we want to add a node level information
                        lambda_param=None # This is only for rate-based functions for kinetics
                        ):

    if normalize_net:
        subj_net_rowsums = subj_net.sum(axis=1)
        subj_net_normalize = subj_net / subj_net_rowsums[:, np.newaxis]
        H = laplacian(subj_net_normalize)
    else:
        H = laplacian(subj_net)

    # Optimization
    r_seed_time = []

    for seed in seeds:
        r_t = []

        x_0 = np.zeros(len(H))
        x_0[seed] = 1
        # Initialize the finite difference method
        x_t_fdm = [x_0.copy()]
        
        for i,t in enumerate(range(1, t_iter, t_step)):
            # Compute with finite difference method
            x_t = heat_diffeq_fdm(x_t_fdm, i, t, H, B, t_step, eq_type=func_type, normalize_dist=normalize_dist, alpha=alpha, node_info=node_info, lambda_param=lambda_param)
            # Rolling list at each time point
            x_t_fdm.append(x_t)
            
            if optim_metric == 'combined':
                r_score = compute_performance(x_t, subj_pet_vec, norm=False)['pearsonr']
                sse_score = compute_performance(x_t, subj_pet_vec, norm=False)['SSE']
                r_t.append(r_score + 1/sse_score)
            if optim_metric == 'pearsonr':
                r_t.append(compute_performance(x_t, subj_pet_vec, norm=False)[optim_metric])
            if optim_metric == 'SSE': # and func_type == 'orig':
                r_t.append(compute_performance(x_t, subj_pet_vec, norm=normalize_dist)[optim_metric])

        r_seed_time.append(np.array(r_t))

    r_seed_time = np.array(r_seed_time)

    # Minimize SSE
    if optim_metric == 'SSE':
        best_seed_ind, best_time_ind = np.unravel_index(r_seed_time.argmin(), r_seed_time.shape)
    # Maximize Pearson's R
    if optim_metric == 'pearsonr':
        best_seed_ind, best_time_ind = np.unravel_index(r_seed_time.argmax(), r_seed_time.shape)
    # Maximize a combined metric of pearson's R + 1/SSE
    if optim_metric == 'combined':
        best_seed_ind, best_time_ind = np.unravel_index(r_seed_time.argmax(), r_seed_time.shape)

    best_time = np.arange(1,t_iter,t_step)[best_time_ind]

    best_x_t = x_t_fdm[best_time_ind]

    return best_seed_ind, best_time, best_x_t, r_seed_time

# Perform a "forward pass" of the network diffusion model to obtain x(t) predictions using provided optimal parameters
def test_ndm_result(row_params, HC_avg_net, MCI_avg_net, AD_avg_net, HC_avg_pet, MCI_avg_pet, AD_avg_pet, region_genetics, atlas, t_step=10, func_type='kinetic_weighted'):
    gene, group, a, l, t_optim, seed, _, _ = row_params

    if gene != None:
        region_gene_exp = region_genetics[region_genetics['Gene']==gene][region_genetics.columns[2:]].T
        region_gene_exp = region_gene_exp.reset_index()
        
        region_gene_exp.rename(columns={region_gene_exp.columns[1]:gene, 'index':'ROI'}, inplace=True)
        region_gene_fsatlas = region_gene_exp.set_index('ROI').reindex(atlas.set_index('ROI').index).reset_index()
        region_gene_fsatlas['exp_ratio'] = region_gene_fsatlas[gene]/np.nanmean(region_gene_fsatlas[gene])
        
        # Impute NaNs with 0's
        region_gene_fsatlas = region_gene_fsatlas.fillna(0)
        
        # Impute the expression ratio with 1's if the previous line filled 0, so we assume genes without data simply express an average ratio
        region_gene_fsatlas.loc[region_gene_fsatlas['exp_ratio'] == 0, 'exp_ratio'] = 1

        region_gene_info = region_gene_fsatlas['exp_ratio']

    if gene == None:
        region_gene_info = None
    
    group_net = []
    group_pet = []
    if group == 'HC':
        group_net = HC_avg_net
        group_pet = HC_avg_pet
    if group == 'MCI':
        group_net = MCI_avg_net
        group_pet = MCI_avg_pet
    if group == 'AD':
        group_net = AD_avg_net
        group_pet = AD_avg_pet

    # Compute graph laplacian and assign beta
    H = laplacian(group_net)
    B = 0.0025
    
    # Initialize with the optimal seed
    x_0 = np.zeros(len(H))
    x_0[seed] = 1
    
    # Initialize the finite difference method
    x_t_fdm = [x_0.copy()]

    for i,t in enumerate(range(1, 300, t_step)):
        # Compute with finite difference method
        x_t = heat_diffeq_fdm(x_t_fdm, i, t, H, B, t_step, eq_type=func_type, normalize_dist=True, alpha=a, node_info=region_gene_info, lambda_param=l)
        # Rolling list at each time point
        x_t_fdm.append(x_t)

        # Only go up to the optimal t
        if t >= t_optim:
            break

    return compute_performance(group_pet, x_t), x_t

