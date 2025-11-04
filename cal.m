clc;clear;close all ;
epsilon = 1e-4; itmax =100 ;mu=1e-4;eta=0.25;option = 0 ;
x0 = [-1.2;1];   % case 1
[xmin, fmin, Xk, Fk, Gk, Lk, nF, nG, IFLAG, nReset] = CG(@Rosenbrock, x0 , epsilon, mu, eta, itmax, option) ;



disp("xmin convert to")
disp(xmin)
% Display the minimum function value found
disp("fmin value is")
disp(fmin)
% Check if the optimization was successful
if IFLAG == 0
    disp('Optimization converged successfully.');
else
    disp('Optimization did not converge.');
end
disp("Number of calculation,nF,nG")
[nF,nG]
Xk'
Fk'
Gk'
Lk'
figure;
% Plot the convergence of the function values
semilogy(1:length(Xk'), Fk(1:length(Xk')), 'o-');
xlabel('Iteration');
ylabel('Function Value');
title('Convergence of Function Values');
grid on;