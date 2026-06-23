%% Comparaison between the method

clear; clc;
addpath('/home/matthieu/Bureau/Tor Vergata/Metodi di Ottimazione per Big Data/Code Matlab Ottimazione');

%% Constant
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

mat2vec = @(X) reshape(X', [], 1);
vec2mat = @(v) reshape(v, 2, [])';


%% Shared Started Point
% Both methods start from the same x0 to ensure a fair comparison.
% Each module x^i is placed at distance r=100 from its reference point s^i,
% so that f3 ≈ 0 at the start and the optimiser focuses on f1 and f2.

rng(42);
X_init = S + [R * ones(M,1), zeros(M,1)];
x0     = mat2vec(X_init);

f0 = analytical_cost(X_init, M, STATIONS, S, LOG_R2);
fprintf('Starting point : f1+f2+f3 = %.4f\n\n', f0);

% Function handles (same for both methods)
obj  = @(v) analytical_cost(vec2mat(v), M, STATIONS, S, LOG_R2);
grad = @(v) mat2vec(analytical_grad(vec2mat(v), M, STATIONS, S, LOG_R2));
hess = @(v) analytical_hess(vec2mat(v), M, STATIONS, S, LOG_R2);


%% Gradient descent with Armijo search
fprintf('=== Method A : Gradient Descent (Armijo) ===\n\n');

opts_gd.stepsize  = 1;        % 1 = Armijo
opts_gd.eps_opt   = 1e-3;
opts_gd.max_it    = 5000;     
opts_gd.f_k       = true;
opts_gd.verbosity = false;    % silent — summary printed below

tic;
[x_gd, f_gd, info_gd] = gradient_method(obj, grad, x0, opts_gd);
t_gd = toc;

fprintf('Flag          : %d', info_gd.flag);
switch info_gd.flag
    case 0; fprintf('  (stationarity reached)\n');
    case 1; fprintf('  (max iterations reached)\n');
    case 2; fprintf('  (line search failed)\n');
end
fprintf('Iterations    : %d\n',   info_gd.it);
fprintf('||grad||_inf  : %.4e\n', info_gd.sup_norm_g);
fprintf('f1+f2+f3      : %.4f\n', f_gd);
fprintf('Time          : %.2f s\n\n', t_gd);


%% Cubic Newton
fprintf('=== Method B : Cubic Newton ===\n\n');

opts_cn.eps_opt   = 1e-3;     % same tolerance as gradient descent
opts_cn.max_it    = 1000;      % same iteration budget
opts_cn.f_k       = true;
opts_cn.verbosity = false;

tic;
[x_cn, f_cn, info_cn] = cubic_newton_method(obj, grad, hess, x0, opts_cn);
t_cn = toc;

fprintf('Flag          : %d', info_cn.flag);
switch info_cn.flag
    case 0; fprintf('  (stationarity reached)\n');
    case 1; fprintf('  (max iterations reached)\n');
    case 2; fprintf('  (sigma too large)\n');
end
fprintf('Iterations    : %d\n',   info_cn.it);
fprintf('||grad||_inf  : %.4e\n', info_cn.sup_norm_g);
fprintf('f1+f2+f3      : %.4f\n', f_cn);
fprintf('Time          : %.2f s\n\n', t_cn);


%% Summary
fprintf('══════════════════════════════════════════════════════\n');
fprintf('%-22s  %12s  %12s\n', 'Metric', 'Grad. Descent', 'Cubic Newton');
fprintf('──────────────────────────────────────────────────────\n');
fprintf('%-22s  %12d  %12d\n', 'Iterations',         info_gd.it,        info_cn.it);
fprintf('%-22s  %12.2f  %12.2f\n', 'Time (s)',        t_gd,              t_cn);
fprintf('%-22s  %12.4f  %12.4f\n', 'f1+f2+f3 final',  f_gd,              f_cn);
fprintf('%-22s  %12.2e  %12.2e\n', '||grad||_inf',    info_gd.sup_norm_g, info_cn.sup_norm_g);
fprintf('%-22s  %12s  %12s\n', 'Converged?', ...
    flag_str(info_gd.flag), flag_str(info_cn.flag));
fprintf('══════════════════════════════════════════════════════\n\n');

% Cost reduction relative to starting point
fprintf('Cost reduction from f0 = %.4f :\n', f0);
fprintf('  Gradient Descent : %.4f  (%.2f%%)\n', f_gd, 100*(f0-f_gd)/f0);
fprintf('  Cubic Newton     : %.4f  (%.2f%%)\n', f_cn, 100*(f0-f_cn)/f0);


%% Plot
% Pad shorter history with its final value so both curves have the same length
n_gd = info_gd.it + 1;
n_cn = info_cn.it + 1;
N    = max(n_gd, n_cn);

hist_gd = [info_gd.f_vec(1:n_gd); ...
           repmat(info_gd.f_vec(n_gd), N - n_gd, 1)];
hist_cn = [info_cn.f_vec(1:n_cn); ...
           repmat(info_cn.f_vec(n_cn), N - n_cn, 1)];

figure('Name', 'Gradient Descent vs Cubic Newton', 'NumberTitle', 'off');

%  Subplot 1 : cost vs iterations
subplot(1,2,1);
semilogy(0:N-1, hist_gd, 'b-',  'LineWidth', 1.5, 'DisplayName', 'Gradient Descent');
hold on;
semilogy(0:N-1, hist_cn, 'r--', 'LineWidth', 1.5, 'DisplayName', 'Cubic Newton');
hold off;
xlabel('Iteration');
ylabel('f_1 + f_2 + f_3  (log scale)');
title('Cost vs Iterations');
legend('Location', 'northeast');
grid on;

%  Subplot 2 : cost vs time 
% Build time axis: assume uniform time per iteration
time_gd = linspace(0, t_gd, n_gd);
time_cn = linspace(0, t_cn, n_cn);

subplot(1,2,2);
semilogy(time_gd, info_gd.f_vec(1:n_gd), 'b-',  'LineWidth', 1.5, ...
         'DisplayName', 'Gradient Descent');
hold on;
semilogy(time_cn, info_cn.f_vec(1:n_cn), 'r--', 'LineWidth', 1.5, ...
         'DisplayName', 'Cubic Newton');
hold off;
xlabel('Time (s)');
ylabel('f_1 + f_2 + f_3  (log scale)');
title('Cost vs Wall-clock Time');
legend('Location', 'northeast');
grid on;

sgtitle('Gradient Descent vs Cubic Newton — f_1 + f_2 + f_3');


%% ══════════════════════════════════════════════════════════════════════════════
%% HELPER FUNCTION
%% ══════════════════════════════════════════════════════════════════════════════
function s = flag_str(flag)
    switch flag
        case 0; s = 'yes';
        case 1; s = 'no (max it)';
        case 2; s = 'no (failed)';
        otherwise; s = '???';
    end
end




function val = analytical_cost(X, m, STATIONS, S, LOG_R2)
    val = compute_f1(X,m) + compute_f2(X,m,STATIONS) + compute_f3(X,S,LOG_R2);
end

function g = analytical_grad(X, m, STATIONS, S, LOG_R2)
    g = grad_f1(X,m) + grad_f2(X,m,STATIONS) + grad_f3(X,S,LOG_R2);
end

function H = analytical_hess(X, m, STATIONS, S, LOG_R2)
    H = hess_f1(X,m) + hess_f2(m) + hess_f3(X,m,S,LOG_R2);
end

% ── f1 ────────────────────────────────────────────────────────────────────────
function val = compute_f1(X, m)
    sq_norms = sum(X.^2, 2);
    sq_dist  = max(sq_norms + sq_norms' - 2*(X*X'), 0);
    mask     = triu(true(m), 1);
    val      = sum(0.1*(1 - exp(-sq_dist(mask))));
end

function g = grad_f1(X, m)
    sq_norms = sum(X.^2, 2);
    sq_dist  = max(sq_norms + sq_norms' - 2*(X*X'), 0);
    W        = 0.2 * exp(-sq_dist);
    g        = sum(W,2) .* X - W*X;
end

function H = hess_f1(X, m)
    dx      = X(:,1) - X(:,1)';
    dy      = X(:,2) - X(:,2)';
    sq_dist = max(dx.^2 + dy.^2, 0);
    A       = 0.2 * exp(-sq_dist);
    nd      = 1 - eye(m);
    C11 = A.*(-1+2*dx.^2).*nd;  C11 = C11 + diag(-sum(C11,2));
    C12 = A.*(2*dx.*dy).*nd;     C12 = C12 + diag(-sum(C12,2));
    C22 = A.*(-1+2*dy.^2).*nd;  C22 = C22 + diag(-sum(C22,2));
    H = zeros(2*m, 2*m);
    H(1:2:end,1:2:end) = C11;
    H(1:2:end,2:2:end) = C12;
    H(2:2:end,1:2:end) = C12;
    H(2:2:end,2:2:end) = C22;
end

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

function H = hess_f2(m)
    H = (10/m) * eye(2*m);
end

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

function H = hess_f3(X, m, S, LOG_R2)
    EPS   = 1e-12;
    diff  = X - S;
    d2    = sum(diff.^2, 2);
    rho   = sqrt(log(1+d2)/LOG_R2);
    h     = 2000*(rho-1) ./ ((rho+EPS).*LOG_R2.*(1+d2));
    dh_dt = (2000/LOG_R2).*(1./(2*(rho+EPS).^3.*LOG_R2.*(1+d2).^2) ...
            - (rho-1)./((rho+EPS).*(1+d2).^2));
    b11   = h + 2*dh_dt.*diff(:,1).^2;
    b12   = 2*dh_dt.*diff(:,1).*diff(:,2);
    b22   = h + 2*dh_dt.*diff(:,2).^2;
    H = zeros(2*m, 2*m);
    H(1:2:end,1:2:end) = diag(b11);
    H(1:2:end,2:2:end) = diag(b12);
    H(2:2:end,1:2:end) = diag(b12);
    H(2:2:end,2:2:end) = diag(b22);
end
