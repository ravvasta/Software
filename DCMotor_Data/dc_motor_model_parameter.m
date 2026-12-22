clear; clc;

files = {'0000.CSV','0001.CSV','0002.CSV','0003.CSV', ...
         '0004.CSV','0005.CSV','0006.CSV'};
volt  = [14.65; 11.87; 10.26; 7.59; 5.63; 3.128; 2.886];
Ts    = 0.05; % 20 S/s

% Matriks Prameter
Theta_ARX1   = zeros(7, 2); % [a1, b1]
Theta_ARX2   = zeros(7, 4); % [a1, a2, b1, b2]
Theta_OE1    = zeros(7, 2); % [b1, f1]
Theta_OE2    = zeros(7, 4); % [b1, b2, f1, f2]
Theta_ARMAX1 = zeros(7, 3); % [a1, b1, c1]
Theta_ARMAX2 = zeros(7, 6); % [a1, a2, b1, b2, c1, c2]

opt_oe = oeOptions('Focus','simulation','EnforceStability',true,'InitialCondition','zero');
opt_am = armaxOptions('Focus','prediction','EnforceStability',true,'InitialCondition','zero');

%% 1. Identifikais
for i = 1:7
    [~, y_raw, u_raw] = read_csv_simple(files{i}, Ts);
    u = u_raw - mean(u_raw(1:30));
    y = y_raw - mean(y_raw(1:30));
    d = iddata(y, u, Ts);
    
    % Estimasi Model
    m_arx1 = arx(d, [1 1 1]);
    m_arx2 = arx(d, [2 2 1]);
    m_oe1  = oe(d, [1 1 1], opt_oe);

    % OE-2
    Kdc      = mean(y(end-49:end)) / mean(u(end-49:end));
    F_init   = poly([0.96 0.86]);
    B_init   = [0, 0.06*Kdc, -0.0544*Kdc];
    init_oe2 = idpoly([], B_init, [], [], F_init, 0, Ts);
    m_oe2    = oe(d, init_oe2, opt_oe);
    m_am1  = armax(d, [1 1 1 1], opt_am);
    
    % ARMAX-2; OE-2
    C_init   = real(poly(0.85 * roots(m_oe2.F)));
    init_am2 = idpoly(m_oe2.F, m_oe2.B, C_init, [], [], 0, Ts);
    m_am2    = armax(d, init_am2, opt_am);
    
    Theta_ARX1(i,:)   = [m_arx1.A(2),   m_arx1.B(2)];
    Theta_ARX2(i,:)   = [m_arx2.A(2:3), m_arx2.B(2:3)];
    Theta_OE1(i,:)    = [m_oe1.B(2),    m_oe1.F(2)];
    Theta_OE2(i,:)    = [m_oe2.B(2:3),  m_oe2.F(2:3)];
    Theta_ARMAX1(i,:) = [m_am1.A(2),    m_am1.B(2),    m_am1.C(2)];
    Theta_ARMAX2(i,:) = [m_am2.A(2:3),  m_am2.B(2:3),  m_am2.C(2:3)];
    
end

%% 2. Matriks Parameter
Uji = (1:7)';

disp('PARAMETER ARX ORDE 1: [a1, b1]');
disp(table(Uji, volt, Theta_ARX1(:,1), Theta_ARX1(:,2), ...
    'VariableNames', {'Uji','Vin_V','a1','b1'}));

disp('PARAMETER ARX ORDE 2: [a1, a2, b1, b2]');
disp(table(Uji, volt, Theta_ARX2(:,1), Theta_ARX2(:,2), Theta_ARX2(:,3), Theta_ARX2(:,4), ...
    'VariableNames', {'Uji','Vin_V','a1','a2','b1','b2'}));

disp('PARAMETER OE ORDE 1: [b1, f1]');
disp(table(Uji, volt, Theta_OE1(:,1), Theta_OE1(:,2), ...
    'VariableNames', {'Uji','Vin_V','b1','f1'}));

disp('PARAMETER OE ORDE 2: [b1, b2, f1, f2]');
disp(table(Uji, volt, Theta_OE2(:,1), Theta_OE2(:,2), Theta_OE2(:,3), Theta_OE2(:,4), ...
    'VariableNames', {'Uji','Vin_V','b1','b2','f1','f2'}));

disp('PARAMETER ARMAX ORDE 1: [a1, b1, c1]');
disp(table(Uji, volt, Theta_ARMAX1(:,1), Theta_ARMAX1(:,2), Theta_ARMAX1(:,3), ...
    'VariableNames', {'Uji','Vin_V','a1','b1','c1'}));

disp('PARAMETER ARMAX ORDE 2: [a1, a2, b1, b2, c1, c2]');
disp(table(Uji, volt, Theta_ARMAX2(:,1), Theta_ARMAX2(:,2), Theta_ARMAX2(:,3), ...
    Theta_ARMAX2(:,4), Theta_ARMAX2(:,5), Theta_ARMAX2(:,6), ...
    'VariableNames', {'Uji','Vin_V','a1','a2','b1','b2','c1','c2'}));

%% Reaf CSV
function [t, ch1, ch2] = read_csv_simple(filename, Ts)
    lines = readlines(filename);
    lines = lines(17:end);
    lines = lines(strlength(strtrim(lines)) > 0);
    ch1 = zeros(length(lines), 1); ch2 = zeros(length(lines), 1);
    for k = 1:length(lines)
        p = split(strtrim(lines(k)), '.');
        ch1(k) = str2double(replace(strtrim(p(2)), ',', '.'));
        ch2(k) = str2double(replace(strtrim(p(3)), ',', '.'));
    end
    t = (0:length(ch1)-1)' * Ts;
end