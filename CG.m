function [xmin, fmin, Xk, Fk, Gk, Lk, nF, nG, IFLAG, nReset] = CG(f, x, epsilon, mu, eta, itmax, option)
% CG: ใช้ระเบียบวิธี Conjugate Gradient (CG) เพื่อหาค่าต่ำสุดของฟังก์ชัน n-มิติ
%
% Input:
%   f       - handle ของฟังก์ชัน (เช่น @Rosenbrock)
%   x       - จุดเริ่มต้น (เวกเตอร์คอลัมน์)
%   epsilon - เกณฑ์การหยุด (norm of gradient)
%   mu, eta - พารามิเตอร์สำหรับ line search (Armijo & Wolfe conditions)
%   itmax   - จำนวนรอบสูงสุด
%   option  - 1: Fletcher-Reeves, 2: Polak-Ribiere
%
% Output:
%   xmin    - จุดต่ำสุดที่พบ
%   fmin    - ค่าฟังก์ชันที่จุดต่ำสุด
%   Xk      - ประวัติของ x ในแต่ละรอบ (n x k)
%   Fk      - ประวัติของ f(x) ในแต่ละรอบ (1 x k)
%   Gk      - ประวัติของ norm(g(x)) ในแต่ละรอบ (1 x k)
%   Lk      - ประวัติของ lambda ในแต่ละรอบ (1 x (k-1))
%   nF, nG  - จำนวนครั้งที่คำนวณ f และ g
%   IFLAG   - 0: สำเร็จ (norm(g) < epsilon), 1: ไม่สำเร็จ (ถึง itmax)
%   nReset  - ประวัติการ reset (0=no, 1=angle, 2=descent) (1 x (k-1))

% --- 1. Initialization (k=0) ---
n = length(x);
if size(x, 2) > 1
    x = x'; % ทำให้เป็นเวกเตอร์คอลัมน์
end

nF = 0; nG = 0;
IFLAG = 1; % สมมติว่าล้มเหลว (ถึง itmax) จนกว่าจะพิสูจน์ได้ว่าสำเร็จ

% Pre-allocate arrays for storage
Xk = zeros(n, itmax + 1);
Fk = zeros(1, itmax + 1);
Gk = zeros(1, itmax + 1);
Lk = zeros(1, itmax);
nReset = zeros(1, itmax);

% คำนวณ f และ g ที่จุดเริ่มต้น (k=0)
% เราจะใช้ options=2 เพื่อเอาทั้ง f และ g ตามที่โจทย์กำหนด
fk = f(x, 1);
gk = f(x,2) ;

nF = nF + 1;
nG = nG + 1;

% เก็บข้อมูลรอบที่ k=0
Xk(:, 1) = x;
Fk(1) = fk;
Gk(1) = norm(gk);

sk = -gk; % ทิศทางแรก
g_old = gk;

% --- 2. Main Iteration Loop ---
% วนลูปสำหรับ k = 1, 2, ..., itmax
for k = 1:itmax
    
    % --- 2.1. Check stopping criterion ---
    % ตรวจสอบ *ก่อน* เริ่มการคำนวณรอบใหม่
    if norm(gk) < epsilon
        IFLAG = 0; % สำเร็จ
        break; % ออกจาก loop
    end

    % --- 2.2. Calculate beta and search direction s_k ---
    if option == 1
        % Fletcher-Reeves
        beta = (gk' * gk) / (g_old' * g_old);
    else
        % Polak-Ribiere
        beta = (gk' * (gk - g_old)) / (g_old' * g_old);
    end
    
    % บังคับให้ beta >= 0 (สำหรับ Polak-Ribiere)
    beta = max(0, beta); 
    
    s_new = -gk + beta * sk;

    % --- 2.3. Watch-dog Reset ---
    reset_flag = 0;
    
    % Check 1: Descent property (g_k^T s_k < 0)
    if gk' * s_new >= 0
        s_new = -gk;
        reset_flag = 2; % รหัส 2: descent property reset
    else
        % Check 2: Angle condition
        cos_angle = (gk' * s_new) / (norm(gk) * norm(s_new));
        % มุมระหว่าง s_new และ -gk
        cos_angle_check = (-gk' * s_new) / (norm(gk) * norm(s_new));
        
        if cos_angle_check < cos(85 * pi / 180)
            s_new = -gk;
            reset_flag = 1; % รหัส 1: angle reset
        end
    end
    
    sk = s_new;
    nReset(k) = reset_flag;

    % --- 2.4. Inexact Line Search (Armijo + Strong Wolfe) ---
    gTs = gk' * sk; % ค่า g_k^T s_k
    
    % เรียกใช้ฟังก์ชัน line search ที่ซ้อนอยู่
    [lambda, f_new, g_new, nF_ls, nG_ls] = line_search_wolfe(f, x, sk, fk, gk, gTs, mu, eta);

    % อัปเดตจำนวนการเรียก
    nF = nF + nF_ls;
    nG = nG + nG_ls;

    % --- 2.5. Update x, f, g ---
    x = x + lambda * sk;
    
    g_old = gk; % เก็บเกรเดียนอันเก่าสำหรับรอบหน้า
    fk = f_new;
    gk = g_new;

    % --- 2.6. Store Results for iteration k ---
    % (เราเก็บผลลัพธ์ของรอบ k ที่ตำแหน่ง k+1 ใน array)
    Lk(k) = lambda;
    Xk(:, k+1) = x;
    Fk(k+1) = fk;
    Gk(k+1) = norm(gk);
    
end % สิ้นสุด for loop

% --- 3. Finalization ---
xmin = x;
fmin = fk;

% หาก loop จบเพราะ IFLAG=0 (สำเร็จ), k คือจำนวนรอบที่ใช้
% หาก loop จบเพราะ IFLAG=1 (ถึง itmax), k คือ itmax
% เราต้องตัดส่วนที่ไม่ได้ใช้ออกจาก array
if IFLAG == 0
    k_final = k; % k คือรอบที่หยุด (เช่น k=10 หมายถึง 10 รอบ)
    Xk = Xk(:, 1:k_final);
    Fk = Fk(1:k_final);
    Gk = Gk(1:k_final);
    Lk = Lk(1:k_final-1); % Lk มี k-1 ตัว
    nReset = nReset(1:k_final-1); % nReset ก็มี k-1 ตัว
else
    % ถ้าถึง itmax (k=itmax)
    k_final = itmax + 1; % เรามี k=0 ถึง k=itmax (ทั้งหมด itmax+1 จุด)
    Xk = Xk(:, 1:k_final);
    Fk = Fk(1:k_final);
    Gk = Gk(1:k_final);
    Lk = Lk(1:itmax); % Lk มี itmax ตัว
    nReset = nReset(1:itmax);
end

end % สิ้นสุดฟังก์ชัน CG

% =========================================================================
% HELPER FUNCTION 1: LINE SEARCH MAIN ROUTINE (Nocedal & Wright, Alg. 3.5)
% =========================================================================
function [lambda, f_new, g_new, nF_add, nG_add] = line_search_wolfe(f, x, s, f0, g0, g0Ts, mu, eta)
% f0, g0 คือค่า f และ g ที่จุด x (จุดเริ่มต้นของ line search)
% g0Ts คือ g0' * s

nF_add = 0;
nG_add = 0;
max_ls_iter = 10; % จำนวนครั้งสูงสุดใน line search

lambda = 1.0; % เริ่มต้นด้วย lambda = 1 (สำคัญสำหรับ CG/Newton)
lambda_prev = 0;
f_prev = f0;

% สำหรับการเรียก f(x,1) เพื่อเอาค่า f เท่านั้น
if mu > 0 
    [f_check] = f(x + lambda * s, 1);
    nF_add = nF_add + 1;
else
    % ถ้า mu = 0 ก็ไม่ต้องเช็ค Armijo
    f_check = f0 - 1; % ให้ผ่าน Armijo เสมอ
end


for i = 1:max_ls_iter
    if (f_check > f0 + mu * lambda * g0Ts) || (i > 1 && f_check >= f_prev)
        % Armijo condition ล้มเหลว -> [lambda_prev, lambda] คือช่วงที่ต้อง zoom
        [lambda, f_new, g_new, nF_zoom, nG_zoom] = zoom(f, x, s, f0, g0Ts, lambda_prev, f_prev, lambda, f_check, mu, eta, nF_add, nG_add);
        nF_add = nF_add + nF_zoom;
        nG_add = nG_add + nG_zoom;
        return;
    end
    
    % ถ้า Armijo ผ่าน, เราต้องคำนวณ g เพื่อเช็ค Wolfe 2
    f_new = f(x + lambda * s, 1);
    g_new = f(x + lambda * s, 2);
    nF_add = nF_add + 1;
    nG_add = nG_add + 1;
    f_check = f_new; % อัปเดต f_check เป็นค่าที่คำนวณได้จริง
    
    g_newTs = g_new' * s;
    
    if abs(g_newTs) <= -eta * g0Ts
        % Strong Wolfe 2 (Curvature) condition ผ่าน!
        return; % สำเร็จ, คืนค่า lambda, f_new, g_new
    end
    
    if g_newTs >= 0
        % ความชันเป็นบวก -> [lambda, lambda_prev] คือช่วงที่ต้อง zoom
        [lambda, f_new, g_new, nF_zoom, nG_zoom] = zoom(f, x, s, f0, g0Ts, lambda, f_new, lambda_prev, f_prev, mu, eta, nF_add, nG_add);
        nF_add = nF_add + nF_zoom;
        nG_add = nG_add + nG_zoom;
        return;
    end
    
    % ถ้ามาถึงตรงนี้: Armijo ผ่าน, Wolfe 2 ไม่ผ่าน (แต่ความชันยังเป็นลบ)
    % เราต้องขยายช่วงค้นหา (step out)
    lambda_prev = lambda;
    f_prev = f_new;
    lambda = lambda * 2; % ขยาย lambda (วิธีง่ายๆ)

    % อัปเดต f_check สำหรับการเช็ค Armijo รอบถัดไป
    if mu > 0
        [f_check] = f(x + lambda * s, 1);
        nF_add = nF_add + 1;
    else
        f_check = f0 - 1;
    end
end

% ถ้าวน loop จนครบแล้วยังไม่เจอ
warning('Line search did not converge.');
% คืนค่าสุดท้ายที่คำนวณได้
lambda = lambda_prev;
f_new = f_prev;
[~, g_new] = f(x + lambda * s, 2);
nG_add = nG_add + 1;
end

% =========================================================================
% HELPER FUNCTION 2: ZOOM FUNCTION (Nocedal & Wright, Alg. 3.6)
% =========================================================================
function [lambda, f_new, g_new, nF_add, nG_add] = zoom(f, x, s, f0, g0Ts, lambda_lo, f_lo, lambda_hi, f_hi, mu, eta, nF_add, nG_add)
% Zoom เพื่อหาจุดในช่วง [lambda_lo, lambda_hi]

max_zoom_iter = 20;

for j = 1:max_zoom_iter
    % ใช้ Bisection (วิธีที่ง่ายที่สุด)
    % (สามารถใช้ cubic interpolation เพื่อประสิทธิภาพที่ดีกว่า)
    lambda = (lambda_lo + lambda_hi) / 2;
    
    x_new = x + lambda * s;
    
    % เราจำเป็นต้องเช็ค f_new เทียบกับ f_lo ตลอด
    f_new = f(x_new,1);
    g_new = f(x_new,2);
    nF_add = nF_add + 1;
    nG_add = nG_add + 1;
    
    [f_lo_val] = f(x + lambda_lo * s, 1);
    nF_add = nF_add + 1;

    
    if (f_new > f0 + mu * lambda * g0Ts) || (f_new >= f_lo_val)
        % Armijo ล้มเหลวที่ lambda, หรือแย่กว่า f_lo
        % จุดที่ดียังคงอยู่ที่ lambda_lo
        lambda_hi = lambda;
        f_hi = f_new;
    else
        % Armijo ผ่านที่ lambda
        g_newTs = g_new' * s;
        
        if abs(g_newTs) <= -eta * g0Ts
            % Wolfe 2 ผ่าน!
            return; % สำเร็จ
        end
        
        % Wolfe 2 ล้มเหลว
        if g_newTs * (lambda_hi - lambda_lo) >= 0
            % ถ้า g_newTs เป็นบวก, จุดที่ดียังอยู่ที่ lambda_lo
            lambda_hi = lambda_lo;
            f_hi = f_lo;
        end
        
        % ถ้า g_newTs เป็นลบ (และ Wolfe 2 ล้มเหลว),
        % lambda กลายเป็นจุดเริ่มต้นใหม่ที่ดีที่สุด
        lambda_lo = lambda;
        f_lo = f_new;
    end
    
    % หยุดถ้าช่วงค้นหาแคบเกินไป
    if abs(lambda_hi - lambda_lo) < 1e-10
        break;
    end
end

% ถ้ามาถึงตรงนี้คือ zoom ไม่สำเร็จ
warning('Zoom function did not converge.');
% คืนค่าที่ดีที่สุดที่หาได้ (lambda, f_new, g_new จากการคำนวณครั้งสุดท้าย)
end
