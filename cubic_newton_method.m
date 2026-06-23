% Cubic Newton method
%
% Class of "Optimization Methods for Big Data",
% Master's Degree in Computer Science Engineering,
% University of Rome "Tor Vergata"
%
% Author: Andrea Cristofari (e-mail: andrea.cristofari@uniroma2.it)
% Date: April 28, 2026

function [x,f,alg_info] = cubic_newton_method(obj,grad,hess,x,opts)
    
    % Input arguments.
    %   obj: objective function
    %   grad: gradient of the objective function
    %   hess: Hessian of the objective function
    %   x: starting point
    %   opts (not mandatory): structure with algorithm options, where
    %       opts.eps_opt is the desired tolerance for stationarity (default 1e-5)
    %       opts.max_it is the maximum number of iterations (default 100000)
    %       opts.f_k is to return or not the objective values computed during the iterations (default false)
    %       opts.verbosity is to print or not iteration details (default true)
    %
    % Output arguments.
    %   x: solution found by the algorithm
    %   f: objective value
    %   alg_info: structure with information on algorithm output, where
    %           alg_info.flag is an integer describing the exit condition, that is,
    %               0 if the stationarity condition is satisfied with the desired tolerance
    %               1 if the maximum number of iterations is reached
    %               2 if the regularization parameter becomes too large
    %            alg_info.it is the number of iterations
    %            alg_info.norm_proj_g is the sup-norm of the gradient
    %            alg_info.f_k is the objective values obtained during the iterations (if desired)
    
    
    % check input and output
    if (nargin < 4)
        error('Too few input arguments.');
    end
    if (nargout < 1)
        error('Too few output arguments.');
    end
    
    % set options
    eps_opt = 1e-5;
    max_it = 100000;
    f_k = false;
    verbosity = true;
    if (nargin == 5)
        if (~isscalar(opts) || ~isstruct(opts))
            error('The third input (which is optional) must be a structure.');
        end
        opts_field = fieldnames(opts);
        for i = 1:length(opts_field)
            switch char(opts_field(i))
                case 'eps_opt'
                    eps_opt = opts.eps_opt;
                    if (~isscalar(eps_opt) || ~isnumeric(eps_opt) || ~isreal(eps_opt) || eps_opt<0e0)
                       error('In the options, ''eps_opt'' must be a non-negative number.');
                    end
                case 'max_it'
                    max_it = opts.max_it;
                    if (~isscalar(max_it) || ~isnumeric(max_it) || ~isreal(max_it) || max_it<1e0)
                       error('In the options, ''max_it'' must be a number greater than or equal to 1.');
                    end
                    max_it = floor(max_it);
                case 'f_k'
                    f_k = opts.f_k;
                    if (~isscalar(f_k) || ~islogical(f_k))
                       error('In the options, ''f_k'' must be a logical.');
                    end
                case 'verbosity'
                    verbosity = opts.verbosity;
                    if (~isscalar(verbosity) || ~islogical(verbosity))
                       error('In the options, ''verbosity'' must be a logical.');
                    end
                otherwise
                    error('Not valid field name in the structure of options.');
            end
        end
    end
    
    % initialization
    it = 0;
    f = obj(x);
    g = grad(x);
    sup_norm_g = norm(g,Inf);
    flag = 0;
    sigma = 1e0;
    sigmamin = 1e-6;
    eta1 = 0.1;
    eta2 = 0.9;
    gamma1 = 0.5;
    gamma2 = 1e0;
    gamma3 = 2e0;
    tau = 1e0;
    sigmamax = 1e20;
    is_successful = true;
    
    if (f_k)
        f_vec = zeros(max_it+1,1);
        f_vec(1) = f;
    end
    
    if (verbosity)
        fprintf('%s%i%s%.4e%s%.4e\n','it = ',it,', f = ',f,', sup-norm of g = ', sup_norm_g);
    end
    
    while (sup_norm_g > eps_opt)
        
        if (is_successful)
            H = hess(x);
        end
        
        % compute an approximate minimizer of the cubic model
        [s,q_decr] = sgm_cubic(g,H,sigma,tau);
        
        f_trial = obj(x+s);
        rho = (f-f_trial)/q_decr;
        
        % set the new point
        if (rho >= eta1)
            x = x + s;
            f = f_trial;
            if (rho >= eta2)
                sigma = max(sigmamin,gamma1*sigma);
            end
            g = grad(x);
            sup_norm_g = norm(g,Inf);
            is_successful = true;
        else
            sigma = gamma3*sigma;
            is_successful = false;
        end
        
        it = it + 1;
        
        if (f_k)
            f_vec(it+1) = f;
        end
        
        if (verbosity)
            fprintf('%s%i%s%.4e%s%.4e\n','it = ',it,', f = ',f,', sup-norm of g = ', sup_norm_g);
        end
        
        if (it >= max_it)
            flag = 1;
            break;
        end
        
        if (sigma >= sigmamax)
            flag = 2;
            break;
        end
        
    end
    
    alg_info.it = it;
    alg_info.sup_norm_g = sup_norm_g;
    alg_info.flag = flag;
    if (f_k)
        alg_info.f_vec = f_vec(1:it+1);
    end
    
end

function [s,q_decr,flag] = sgm_cubic(g,H,sigma,tau)
    
    % parameters for line search
    alpha0 = 1e0;
    gamma = 1e-2;
    delta = 5e-1;
    alpha_min = 1e-20;
    
    % parameters for direction
    c_min = 1e-10;
    c_max = 1e10;
    
    % other parameters
    max_it = 100000;
    verbosity = false;
    
    % start from the Cauchy point (i.e., the minimizer of the cubic model along -g)
    sq_norm_g = g'*g;
    gHg = g'*H*g;
    s = -(2e0*sq_norm_g/(gHg+sqrt(gHg*gHg+2e0*sigma*sq_norm_g*sq_norm_g*sqrt(sq_norm_g))))*g;
    
    % initialization
    it = 0;
    flag = 0;
    sq_norm_s = s'*s;
    [m,gm,q,gq] = cubic_model(s,g,1e0,H*s,sq_norm_s);
    sq_norm_gm = gm'*gm;
    if (m >= 0e0)
        s = 0e0;
        m = 0e0;
        gm = g;
        gq = g;
        sq_norm_gm = 0e0;
    end
    
    if verbosity
        fprintf('%s%i%s%.4e%s%.4e\n','  inner it = ',it,', m = ',m,', squared norm of g = ', sq_norm_gm);
    end
    
    while (sqrt(sq_norm_gm) > tau*sq_norm_s)
        
        % compute the search direction
        if (it >= 1)
            s_sgm = s - s_old;
            y_sgm = gm - gm_old;
            sy_sgm = s_sgm'*y_sgm;
            if (sy_sgm > 0e0)
                c = (s_sgm'*s_sgm)/sy_sgm;
                if (c < c_min)
                    c = sy_sgm/(y_sgm'*y_sgm);
                    if (c < c_min)
                        c = c_min;
                    else
                        c = min(c,c_max);
                    end
                else
                    c = min(c,c_max);
                end
            else
                c = min(c_max,max(1e0,sqrt((s'*s)/(gm'*gm))));
            end
            d = -c*gm;
        else
            d = -gm;
        end
        
        % compute the stepsize (Armijo line search)
        gamma_gd = gamma*gm'*d;
        alpha = alpha0;
        s_trial = s + alpha*d;
        Hd = H*d;
        sq_norm_s_trial = s_trial'*s_trial;
        [m_trial,gm_trial,q_trial,gq_trial] = cubic_model(s_trial,gq,alpha,Hd,sq_norm_s_trial);
        while (m_trial > m + alpha*gamma_gd)
            alpha = alpha*delta;
            if (alpha < alpha_min)
                flag = 2;
                break;
            end
            s_trial = s + alpha*d;
            sq_norm_s_trial = s_trial'*s_trial;
            [m_trial,gm_trial,q_trial,gq_trial] = cubic_model(s_trial,gq,alpha,Hd,sq_norm_s_trial);
        end
        
        if (flag == 2)
            break;
        end
        
        s_old = s;
        
        % set the new point
        s = s_trial;
        m = m_trial;
        gm = gm_trial;
        q = q_trial;
        gq = gq_trial;
        sq_norm_gm = gm'*gm;
        sq_norm_s = sq_norm_s_trial;
        
        it = it + 1;
        
        if verbosity
            fprintf('%s%i%s%.4e%s%.4e\n','  inner it = ',it,', m = ',m,', squared norm of g = ', sq_norm_gm);
        end
        
        if (it >= max_it)
            flag = 1;
            break;
        end
        
        gm_old = gm;
        
    end
    
    q_decr = -q;
    
    function [m,gm,q,gq] = cubic_model(s,gq,alpha,Hd,sq_norm_s)
        
        % Function to evaluate the cubic model at s + alpha*d, where s is the current point, alpha is a stepsize and d is a direction
        %
        % Input.
        %   s: current point
        %   gq: current gradient of the quadratic model
        %   alpha: stepsize
        %   Hd: Hessian-direction product
        %   sq_norm_s: squared norm of s
        %
        % Output.
        %   m: value of the cubic model at the new point
        %   gm: gradient of the cubic model at the new point
        %   q: value of the quadratic model at the new point
        %   gq: gradient of the quadratic model at the new point
        %
        % To evaluate the cubic model at a point v, just use s = v, gq = g, alpha = 1, Hd = H*v and sq_norm_s = v'*v
        
        norm_s = sqrt(sq_norm_s);
        gq = gq + alpha*Hd;
        q = 0.5*(gq+g)'*s;
        m = q + (sigma/6e0)*sq_norm_s*norm_s;
        gm = gq + 5e-1*sigma*norm_s*s;
        
    end
    
end