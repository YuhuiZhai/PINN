import numpy as np

def get_fix_r_var_q_group(r):
    # fix r_outer, var r_inner
    qs = None
    qmax = None
    base = 1e-4
        
    if r == 0.02:    
        qmax = 1.1
        qs = np.array(
            [0.1, 0.25, 0.5, 0.75, 1]
        ) 

    if r == 0.04:
        qmax = 4.5
        qs = np.array(
            [0.5, 1, 2, 4, 4.5]
        ) 
        
    if r == 0.08:
        qmax = 16
        qs = np.array(
            [0.5, 1, 4, 8, 16]
        ) 
        
    if r == 0.16:
        qmax = 76
        qs = np.array(
            [1, 16, 32, 64, 76]
        ) 
      
    if r == 0.32:
        qmax = 330
        qs = np.array(
            [1, 64, 128, 256, 330]
        ) 
        
    return qs

def get_fix_h_var_q_group(h):
    # fix height, var q
    qs = None
    qmax = None
    base = 1e-4
    if h == 0.1:    
        qmax = 1000
        qs = np.array(
            [1, 250, 500, 750, 1000]
        ) 
    
    if h == 0.5:    
        qmax = 180
        qs = np.array(
            [1, 45, 90, 135, 180]
        ) 
    
    
    if h == 1:    
        qmax = 45
        qs = np.array(
            [10, 20, 30, 40]
        ) 
        
    if h == 2:    
        qmax = 45
        qs = np.array(
            [1, 10, 20, 40, 45]
        ) 
    
    return qs