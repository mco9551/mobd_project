% Gradient method
%
% Class of "Optimization Methods for Big Data",
% Master's Degree in Computer Science Engineering,
% University of Rome "Tor Vergata"
%
% Author: Andrea Cristofari (e-mail: andrea.cristofari@uniroma2.it)
% Date: April 10, 2026

function [x,f,alg_info] = gradient_method(obj,grad,x,opts)
    
    % Input arguments.
    %   obj: objective function
    %   grad: gradient of the objective function
    %   x: starting point
    %   opts (not mandatory): structure with algorithm options, where
    %       opts.stepsize indicates the stepsize, i.e., 1 Armijo (default), 2 constant, 3 Polyak, 4 diminishing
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
    %               2 if the line search failed
    %            alg_info.it is the number of iterations
    %            alg_info.norm_proj_g is the sup-norm of the gradient
    %            alg_info.f_k is the objective values obtained during the iterations (if desired)
    
    
    % check input and output
    if (nargin < 3)
        error('Too few input arguments.');
    end
    if (nargout < 1)
        error('Too few output arguments.');
    end
    
    % set options
    stepsize = 1;
    eps_opt = 1e-5;
    max_it = 100000;
    f_k = false;
    verbosity = true;
    if (nargin == 4)
        if (~isscalar(opts) || ~isstruct(opts))
            error('The third input (which is optional) must be a structure.');
        end
        opts_field = fieldnames(opts);
        for i = 1:length(opts_field)
            switch char(opts_field(i))
                case 'stepsize'
                    stepsize = opts.stepsize;
                    if (~isscalar(stepsize) || ~isnumeric(stepsize) || ~isreal(stepsize) || ~ismember(stepsize,1:4))
                       error('In the options, ''stepsize'' must be an integer between 1 and 4.');
                    end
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
                    if ~islogical(f_k)
                       error('In the options, ''f_k'' must be a logical.');
                    end
                case 'verbosity'
                    verbosity = opts.verbosity;
                    if ~islogical(verbosity)
                       error('In the options, ''verbosity'' must be a logical.');
                    end
                otherwise
                    error('Not valid field name in the structure of options.');
            end
        end
    end
    
    % parameters for line search
    alpha0 = 1e-3;
    gamma = 1e-2;
    delta = 5e-1;
    alpha_min = 1e-20;
    
    % initialization
    it = 0;
    f = obj(x);
    g = grad(x);
    sup_norm_g = norm(g,Inf);
    flag = 0;
    
    if (f_k)
        f_vec = zeros(max_it+1,1);
        f_vec(1) = f;
    end
    
    if (verbosity)
        fprintf('%s%i%s%.4e%s%.4e\n','it = ',it,', f = ',f,', sup-norm of g = ', sup_norm_g);
    end
    
    while (sup_norm_g > eps_opt)
        
        % compute the search direction
        d = -g;
        
        % compute the stepsize
        switch stepsize
            
            case 1
                % Armijo line search
                gamma_gd = gamma*g'*d;
                alpha = alpha0;
                x_trial = x + alpha*d;
                f_trial = obj(x_trial);
                while (f_trial > f + alpha*gamma_gd)
                    alpha = alpha*delta;
                    if (alpha < alpha_min)
                        flag = 2;
                        break;
                    end
                    x_trial = x + alpha*d;
                    f_trial = obj(x_trial);
                end
                if (flag == 2)
                    break;
                end
                
            case 2
                % constant stepsize
                alpha = 1e-3;
                x_trial = x + alpha*d;
                f_trial = obj(x_trial);
                
            case 3
                % Polyak stepsize
                alpha = f/(g'*g);
                x_trial = x + alpha*d;
                f_trial = obj(x_trial);
                
            case 4
                % diminishing stepsize
                alpha = 1e-3/(it+1);
                x_trial = x + alpha*d;
                f_trial = obj(x_trial);
                
        end
        
        % set the new point
        x = x_trial;
        f = f_trial;
        g = grad(x);
        sup_norm_g = norm(g,Inf);
        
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
        
    end
    
    alg_info.it = it;
    alg_info.sup_norm_g = sup_norm_g;
    alg_info.flag = flag;
    if (f_k)
        alg_info.f_vec = f_vec(1:it+1);
    end
    
end