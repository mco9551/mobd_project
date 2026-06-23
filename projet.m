%% Optimization project
clear; clc;

%% Initialize Constants
M      = 1000;
R      = 100.0;
LOG_R2 = log(1 + R^2);

STATIONS = [   0,    0 ;
             100,  100 ;
            -100,  100 ;
            -100, -100 ;
             100, -100 ];

i_vec  = (1:M)';
coords = ((-1).^i_vec) .* i_vec .* 0.2;
S      = [coords, coords];

SIMULATOR = './mobd';
%convertion Matrix (m*2) to (2m*1) to use the method coded in classe
mat2vec = @(X) reshape(X', [], 1);
vec2mat = @(v) reshape(v, 2, [])';


%each modul x^i is positioned at r = 100 of his s^i point
%so f3 ≈ 0 from the start

rng(42); % allows to have a deterministic random
if isfile('x.txt')
    fprintf('loading existing x.txt...\n');
    X_init = load_x('x.txt');
else
    fprintf('no x.txt found, initialization from s^i...\n');
    rng(42);
    X_init = S + [R * ones(M,1), zeros(M,1)];
end
x0     = mat2vec(X_init);                    % (2m×1)

fprintf('=== Initialization ===\n');
fprintf('  f1+f2+f3 initial = %.2f\n\n', analytical_cost(X_init, M, STATIONS, S, LOG_R2));


%% Cubic Newton on f1 + f2 +f3
fprintf('=== Cubic Newton on f1+f2+f3 ===\n\n');

obj  = @(v) analytical_cost(vec2mat(v), M, STATIONS, S, LOG_R2);
grad = @(v) mat2vec(analytical_grad(vec2mat(v), M, STATIONS, S, LOG_R2));
hess = @(v) analytical_hess(vec2mat(v), M, STATIONS, S, LOG_R2);

opts_cn.eps_opt   = 1e-2;
opts_cn.max_it    = 1000;
opts_cn.f_k       = true;
opts_cn.verbosity = true;

tic;
[x_opt, f_opt, info_cn] = cubic_newton_method(obj, grad, hess, x0, opts_cn);
t_cn = toc;

X_opt = vec2mat(x_opt);

fprintf('\n--- Results Cubic Newton ---\n');
fprintf('Flag    : %d', info_cn.flag);
switch info_cn.flag
    case 0; fprintf('  (stationary condition satisfied)\n');
    case 1; fprintf('  (max iterations reached)\n');
    case 2; fprintf('  (regularization parameter too large)\n');
end
fprintf('Iter    : %d\n',   info_cn.it);
fprintf('‖∇f‖∞   : %.2e\n', info_cn.sup_norm_g);
fprintf('f1+f2+f3: %.4f\n', f_opt);
fprintf('Time   : %.1f s\n\n', t_cn);

% Courb phase 1
figure;
semilogy(0:info_cn.it, info_cn.f_vec(1:info_cn.it+1), 'b-o', ...
         'LineWidth',1.5, 'MarkerSize',3);
xlabel('Iteration'); ylabel('f_1+f_2+f_3 (log)');
title('Cubic Newton'); grid on;

% Intermediate save
save_x(X_opt, 'x.txt');
fprintf('Points saved in x.txt\n\n');


%% Local search with f4
fprintf('=== Local search on f_total ===\n\n');

% Initial evaluation of f4
f123_init = analytical_cost(X_opt, M, STATIONS, S, LOG_R2);
f4_init   = call_simulator(X_opt, SIMULATOR);
f_init    = f123_init + f4_init;

fprintf(' Starting point f_total:\n');
fprintf('  f1+f2+f3 = %.2f\n', f123_init);
fprintf('  f4       = %.2f\n', f4_init);
fprintf('  f_total  = %.2f\n\n', f_init);

% Parameters
N_iter       = 80;
sigma        = 5.0;
decay        = 0.95;
n_no_improve = 0;
n_accept     = 0;
history_f    = zeros(N_iter+1, 1);
history_f(1) = f_init;
X_best       = X_opt;
f_best       = f_init;

fprintf('Number of iteration  : %d (~%.0f min)\n\n', N_iter, N_iter*10/60);
fprintf('%6s  %14s  %14s  %14s  %8s  %6s\n', ...
        'iter','f_trial','f_best','gain','accept','sigma');
fprintf('%s\n', repmat('-',1,72));

tic;
for iter = 1:N_iter

    % Gaussian pertubation around the starting point
    X_trial = X_best + sigma * randn(M, 2);

    % Total cost evaluation
    f123_trial = analytical_cost(X_trial, M, STATIONS, S, LOG_R2);
    f4_trial   = call_simulator(X_trial, SIMULATOR);
    f_trial    = f123_trial + f4_trial;

    % Accept / Reject
    gain = f_best - f_trial;
    if f_trial < f_best
        X_best       = X_trial;
        f_best       = f_trial;
        n_accept     = n_accept + 1;
        n_no_improve = 0;
        accept_str   = 'yes';
    else
        n_no_improve = n_no_improve + 1;
        accept_str   = 'no';
    end

    history_f(iter+1) = f_best;

    % Reduction of sigma after 10 reject iteration
    if n_no_improve >= 10
        sigma        = sigma * decay;
        n_no_improve = 0;
    end

    fprintf('%6d  %14.2f  %14.2f  %14.2f  %8s  %6.3f\n', ...
            iter, f_trial, f_best, gain, accept_str, sigma);
end
t_ls = toc;

save_x(X_best, 'x.txt');


%% Final result
f123_final = analytical_cost(X_best, M, STATIONS, S, LOG_R2);
f4_final   = call_simulator(X_best, SIMULATOR);
f_final    = f123_final + f4_final;

fprintf('\n=== Final Results ===\n');
fprintf(' (Cubic Newton) : %.1f s, %d iterations\n', t_cn, info_cn.it);
fprintf(' (Local search) : %.1f min, %d/%d acceptations\n', ...
        t_ls/60, n_accept, N_iter);
fprintf('\nInitial cost (init)    : %.2f\n', ...
        analytical_cost(X_init, M, STATIONS, S, LOG_R2));
fprintf('After Newton                : %.2f  (f1+f2+f3 only)\n', f_opt);
fprintf('After Newton       (total)  : %.2f\n', f_init);
fprintf('After Local Search (total)  : %.2f\n', f_final);
fprintf('\nFinal solution detail :\n');
fprintf('  f1+f2+f3 = %.2f\n', f123_final);
fprintf('  f4       = %.2f\n', f4_final);
fprintf('  f_total  = %.2f\n', f_final);
fprintf('\final solution saved in x.txt\n');

% Courb local search
figure;
plot(0:N_iter, history_f/1e6, 'r-o', 'LineWidth',1.5, 'MarkerSize',4);
xlabel('Iteration'); ylabel('f_{total} (×10^6)');
title('Local search on f_{total}'); grid on;


%% Local Fonction

%% Cost and Gradient functions (f1+f2+f3)
function val = analytical_cost(X, m, STATIONS, S, LOG_R2)
    val = compute_f1(X,m) + compute_f2(X,m,STATIONS) + compute_f3(X,S,LOG_R2);
end

function g = analytical_grad(X, m, STATIONS, S, LOG_R2)
    g = grad_f1(X,m) + grad_f2(X,m,STATIONS) + grad_f3(X,S,LOG_R2);
end

%% Hessian 2000×2000 (f1+f2+f3)
function H = analytical_hess(X, m, STATIONS, S, LOG_R2)
    H = hess_f1(X,m) + hess_f2(m) + hess_f3(X,m,S,LOG_R2);
end

function H = hess_f1(X, m)
    dx      = X(:,1) - X(:,1)';
    dy      = X(:,2) - X(:,2)';
    sq_dist = max(dx.^2 + dy.^2, 0);
    A       = 0.2 * exp(-sq_dist);
    no_diag = 1 - eye(m);
    C11_off = A .* (-1 + 2*dx.^2) .* no_diag;
    C12_off = A .* (2*dx.*dy)     .* no_diag;
    C22_off = A .* (-1 + 2*dy.^2) .* no_diag;
    C11 = C11_off + diag(-sum(C11_off,2));
    C12 = C12_off + diag(-sum(C12_off,2));
    C22 = C22_off + diag(-sum(C22_off,2));
    H = zeros(2*m, 2*m);
    H(1:2:end,1:2:end) = C11;
    H(1:2:end,2:2:end) = C12;
    H(2:2:end,1:2:end) = C12;
    H(2:2:end,2:2:end) = C22;
end

function H = hess_f2(m)
    H = (10/m) * eye(2*m);
end

function H = hess_f3(X, m, S, LOG_R2)
    EPS    = 1e-12;
    diff   = X - S;
    d2     = sum(diff.^2, 2);
    rho    = sqrt(log(1+d2)/LOG_R2);
    h      = 2000*(rho-1) ./ ((rho+EPS).*LOG_R2.*(1+d2));
    dh_dt  = (2000/LOG_R2) .* (1./(2*(rho+EPS).^3.*LOG_R2.*(1+d2).^2) ...
             - (rho-1)./((rho+EPS).*(1+d2).^2));
    b11    = h + 2*dh_dt.*diff(:,1).^2;
    b12    = 2*dh_dt.*diff(:,1).*diff(:,2);
    b22    = h + 2*dh_dt.*diff(:,2).^2;
    H = zeros(2*m, 2*m);
    H(1:2:end,1:2:end) = diag(b11);
    H(1:2:end,2:2:end) = diag(b12);
    H(2:2:end,1:2:end) = diag(b12);
    H(2:2:end,2:2:end) = diag(b22);
end

%% f1
function val = compute_f1(X, m)
    sq_norms = sum(X.^2, 2);
    sq_dist  = max(sq_norms + sq_norms' - 2*(X*X'), 0);
    mask     = triu(true(m), 1);
    val      = sum(0.1*(1 - exp(-sq_dist(mask))));
end

function g = grad_f1(X, m)
    sq_norms  = sum(X.^2, 2);
    sq_dist   = max(sq_norms + sq_norms' - 2*(X*X'), 0);
    W         = 0.2 * exp(-sq_dist);
    g         = sum(W,2) .* X - W*X;
end

%% f2
function val = compute_f2(X, m, Z)
    val = 0;
    for q = 1:size(Z,1)
        val = val + sum(sum((X - Z(q,:)).^2));
    end
    val = val / m;
end

function g = grad_f2(X, m, Z)
    g = zeros(size(X));
    for q = 1:size(Z,1)
        g = g + (X - Z(q,:));
    end
    g = (2/m) * g;
end

%% f3
function val = compute_f3(X, S, LOG_R2)
    d2  = sum((X-S).^2, 2);
    rho = sqrt(log(1+d2)/LOG_R2);
    val = 1000 * sum((rho-1).^2);
end

function g = grad_f3(X, S, LOG_R2)
    EPS    = 1e-12;
    diff   = X - S;
    d2     = sum(diff.^2, 2);
    rho    = sqrt(log(1+d2)/LOG_R2);
    factor = 2000*(rho-1) ./ ((rho+EPS).*LOG_R2.*(1+d2));
    g      = factor .* diff;
end

%% Simulateur f4
function f4 = call_simulator(X, simulator_path)
    save_x(X, 'x.txt');
    [status, result] = system([simulator_path ' x.txt -b']);
    if status ~= 0
        error('Simulator unvailable : %s', simulator_path);
    end
    f4 = str2double(strtrim(result));
    if isnan(f4)
        error('Unreadable results : "%s"', result);
    end
end

%% I/O
function save_x(X, filepath)
    fid = fopen(filepath, 'w');
    fprintf(fid, '%.10f\n', reshape(X', [], 1));
    fclose(fid);
end

function X = load_x(filepath)
    X = reshape(load(filepath), 2, [])';
end