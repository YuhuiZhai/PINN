from pinn.train.train_para import train
from pinn.default.default import *
from pinn.tests.test_speedscale import test_rho_v_q 
from runs.test_group import get_fix_r_var_q_group

def fix_r_var_q(r_inner=0.02, test=False):
    mode = 'dome'
    config = get_run_config(mode=mode)    
    config['r_inner'] = r_inner

    pre = 1e-4
    qs = get_fix_r_var_q_group(r_inner)
    
    if test:
        for q in qs:
            cfg = config.copy()
            cfg["q"] = q * pre
            test_rho_v_q(mode=mode, config=cfg, savepath=f'./test_speedscale/plot_{q}.png')
            
        samplers = get_default_samplers(mode, cfg)
        print('Sampler Tag')
        for s in samplers:
            print('------', samplers[s].get_tag())
    else:
        
        for q in qs:
            cfg = config.copy()
            cfg["q"] = q * pre
            ckpt_dir = config['ckpt_dir'] + (f'/r_{r_inner}/q_{q}')
            plot_dir = config['plot_dir'] + (f'/r_{r_inner}/q_{q}')
            loss_dir = config['loss_dir'] + (f'/r_{r_inner}/q_{q}')
            cfg['ckpt_dir'] = ckpt_dir
            cfg['plot_dir'] = plot_dir
            cfg['loss_dir'] = loss_dir
            
            nn = PINN(
                in_dim=3, out_dim=config['out_dim'],
                width=config['width'], 
                depth=config['depth'],
                activation=config['activation'],
                fourier_dim=config['fourier_dim'], 
                fourier_sigma=config['fourier_sigma'],
                output_transform=transform(config),
                device=get_default_device(),
            )    
            
            train(mode=mode, nn=nn, cfg=cfg)
    return 


if __name__ == '__main__':
    fix_r_var_q(r_inner=0.32, test=False)