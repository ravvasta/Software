clear; clc; close all;

files  = {'0000.CSV','0001.CSV','0002.CSV','0003.CSV', ...
          '0004.CSV','0005.CSV','0006.CSV'};
volt   = [14.65; 11.87; 10.26; 7.59; 5.63; 3.128; 2.886];
Ts     = 0.05;
names  = {'ARX-1'; 'ARX-2'; 'OE-1'; 'OE-2'; 'ARMAX-1'; 'ARMAX-2'};
n_par  = [2; 4; 2; 4; 3; 6]; % Jumlah parameter masing-masing model

opt_oe = oeOptions('Focus','simulation','EnforceStability',true,'InitialCondition','zero');
opt_am = armaxOptions('Focus','prediction','EnforceStability',true,'InitialCondition','zero');

DataID = cell(7,1);  t_all = cell(7,1);  u_ss = zeros(7,1);
Models = cell(7,6);

RMSE_1s = zeros(7,6);  RMSE_sim = zeros(7,6);  MAE_sim = zeros(7,6);
FIT_sim = zeros(7,6);  R2_sim   = zeros(7,6);
AIC_val = zeros(7,6);  BIC_val  = zeros(7,6);  R1_val  = zeros(7,6);

%% 1. Identifikasi
for i = 1:7
    [t, y_raw, u_raw] = read_csv_simple(files{i}, Ts);
    u = u_raw - mean(u_raw(1:30));
    y = y_raw - mean(y_raw(1:30));
    d = iddata(y, u, Ts);
    
    DataID{i} = d;  t_all{i} = t;  u_ss(i) = mean(u(end-49:end));
    
    % Estimasi model
    m_arx1 = arx(d, [1 1 1]);
    m_arx2 = arx(d, [2 2 1]);
    m_oe1  = oe(d, [1 1 1], opt_oe);
    Kdc      = mean(y(end-49:end)) / u_ss(i);
    init_oe2 = idpoly([], [0, 0.06*Kdc, -0.0544*Kdc], [], [], poly([0.96 0.86]), 0, Ts);
    m_oe2    = oe(d, init_oe2, opt_oe);
    
    m_am1    = armax(d, [1 1 1 1], opt_am);
    C_init   = real(poly(0.85 * roots(m_oe2.F)));
    init_am2 = idpoly(m_oe2.F, m_oe2.B, C_init, [], [], 0, Ts);
    m_am2    = armax(d, init_am2, opt_am);
    
    Models(i,:) = {m_arx1, m_arx2, m_oe1, m_oe2, m_am1, m_am2};
    
    % Evaluasi Metrik
    y_eff = y(3:end);
    N_eff = length(y_eff);
    
    for j = 1:6
        m = Models{i,j};
        yp = predict(m, d, 1);
        [ys, fit_pct] = compare(d, m);
        
        e_1s  = y_eff - yp.OutputData(3:end);
        e_sim = y_eff - ys.OutputData(3:end);
        mse_1s = mean(e_1s.^2);
        
        RMSE_1s(i,j)  = sqrt(mse_1s);
        RMSE_sim(i,j) = sqrt(mean(e_sim.^2));
        MAE_sim(i,j)  = mean(abs(e_sim));
        FIT_sim(i,j)  = fit_pct;
        R2_sim(i,j)   = (1 - sum(e_sim.^2) / sum((y_eff - mean(y_eff)).^2)) * 100;
        AIC_val(i,j)  = N_eff * log(mse_1s) + 2 * n_par(j);
        BIC_val(i,j)  = N_eff * log(mse_1s) + n_par(j) * log(N_eff);
        
        ez = e_1s - mean(e_1s);
        R1_val(i,j) = sum(ez(1:end-1) .* ez(2:end)) / sum(ez.^2);
    end
end

%% 2. Metrik Performa
T_Avg = table(names, n_par, ...
    mean(RMSE_1s)', mean(RMSE_sim)', mean(MAE_sim)', ...
    mean(FIT_sim)', mean(R2_sim)', mean(AIC_val)', mean(BIC_val)', mean(R1_val)', ...
    'VariableNames', {'Model','np','RMSE_1Step','RMSE_Sim','MAE_Sim', ...
                      'FIT_Sim_pct','R2_Sim_pct','AIC','BIC','Lag1_r1'});
disp('=== TABEL RATA-RATA PERFORMA MODEL (7 PENGUJIAN) ===');
disp(T_Avg);

%% 3. Cross Val
idx_train = 3;
CV_FIT  = zeros(7,6);
CV_RMSE = zeros(7,6);

for i = 1:7
    y_val = DataID{i}.OutputData;
    u_val = DataID{i}.InputData * (u_ss(idx_train) / u_ss(i));
    d_val = iddata(y_val, u_val, Ts);
    
    for j = 1:6
        [ys_cv, fit_cv] = compare(d_val, Models{idx_train, j});
        CV_FIT(i,j)  = fit_cv;
        CV_RMSE(i,j) = sqrt(mean((y_val(3:end) - ys_cv.OutputData(3:end)).^2));
    end
end

Uji = (1:7)';
T_CV = table(Uji, volt, CV_FIT(:,1), CV_FIT(:,2), CV_FIT(:,3), ...
             CV_FIT(:,4), CV_FIT(:,5), CV_FIT(:,6), ...
    'VariableNames', {'Uji','Vin_V','ARX1_FIT','ARX2_FIT','OE1_FIT', ...
                      'OE2_FIT','ARMAX1_FIT','ARMAX2_FIT'});
disp('=== TABEL CROSS-VALIDATION FIT (%) — DILATIH PADA UJI 3 (10.26 V) ===');
disp(T_CV);

%% 4. Grafik Perbandingan Simulasi
d3 = DataID{3};  t3 = t_all{3};  y3 = d3.OutputData;
[ys_arx1, f_arx1] = compare(d3, Models{3,1});
[ys_am1,  f_am1]  = compare(d3, Models{3,5});
[ys_am2,  f_am2]  = compare(d3, Models{3,6});
[ys_oe2,  f_oe2]  = compare(d3, Models{3,4});

figure('Color','w','Position',[100 100 760 320]);
subplot(1,2,1); hold on; grid on;
plot(t3, y3, 'k-', 'LineWidth', 1.5, 'DisplayName', 'Aktual');
plot(t3, ys_arx1.OutputData, '--', 'LineWidth', 1.1, 'DisplayName', sprintf('ARX-1 (%.2f%%)', f_arx1));
plot(t3, ys_am1.OutputData,  '-.', 'LineWidth', 1.2, 'DisplayName', sprintf('ARMAX-1 (%.2f%%)', f_am1));
plot(t3, ys_am2.OutputData,  '-',  'LineWidth', 1.3, 'DisplayName', sprintf('ARMAX-2 (%.2f%%)', f_am2));
plot(t3, ys_oe2.OutputData,  ':',  'LineWidth', 1.5, 'DisplayName', sprintf('OE-2 (%.2f%%)', f_oe2));
xlim([1.5 19.5]); xlabel('Waktu (s)'); ylabel('Output y(k) (V)');
title('(a) Simulasi Free-Run Penuh (Uji 3)'); legend('Location','southeast');

subplot(1,2,2); hold on; grid on;
plot(t3, y3, 'k-', 'LineWidth', 1.6, 'DisplayName', 'Aktual');
plot(t3, ys_arx1.OutputData, '--', 'LineWidth', 1.1, 'DisplayName', 'ARX-1 (Orde 1)');
plot(t3, ys_am1.OutputData,  '-.', 'LineWidth', 1.2, 'DisplayName', 'ARMAX-1 (Orde 1)');
plot(t3, ys_am2.OutputData,  '-',  'LineWidth', 1.3, 'DisplayName', 'ARMAX-2 (Orde 2)');
plot(t3, ys_oe2.OutputData,  ':',  'LineWidth', 1.5, 'DisplayName', 'OE-2 (Orde 2)');
xlim([2.6 7.5]); xlabel('Waktu (s)'); ylabel('Output y(k) (V)');
title('(b) Zoom Area Transien'); legend('Location','southeast');
exportgraphics(gcf, 'fig4c_1_perbandingan_orde.png', 'Resolution', 300);

%% 5. Grafik Residual Error
yp_arx1 = predict(Models{3,1}, d3, 1);  e1_arx1 = y3(3:end) - yp_arx1.OutputData(3:end);
yp_am1  = predict(Models{3,5}, d3, 1);  e1_am1  = y3(3:end) - yp_am1.OutputData(3:end);
yp_am2  = predict(Models{3,6}, d3, 1);  e1_am2  = y3(3:end) - yp_am2.OutputData(3:end);
esim_am1 = y3(3:end) - ys_am1.OutputData(3:end);
esim_am2 = y3(3:end) - ys_am2.OutputData(3:end);

lags = 1:12;  acf_arx1 = zeros(1,12);  acf_am1 = zeros(1,12);  acf_am2 = zeros(1,12);
z1 = e1_arx1 - mean(e1_arx1);  z2 = e1_am1 - mean(e1_am1);  z3 = e1_am2 - mean(e1_am2);
for L = lags
    acf_arx1(L) = sum(z1(1:end-L).*z1(L+1:end)) / sum(z1.^2);
    acf_am1(L)  = sum(z2(1:end-L).*z2(L+1:end)) / sum(z2.^2);
    acf_am2(L)  = sum(z3(1:end-L).*z3(L+1:end)) / sum(z3.^2);
end
conf95 = 1.96 / sqrt(length(z3));

figure('Color','w','Position',[120 120 760 320]);
subplot(1,2,1); hold on; grid on;
plot(t3(3:end), esim_am1, 'DisplayName', sprintf('ARMAX-1 Sim (RMSE %.3f V)', sqrt(mean(esim_am1.^2))));
plot(t3(3:end), esim_am2, 'DisplayName', sprintf('ARMAX-2 Sim (RMSE %.3f V)', sqrt(mean(esim_am2.^2))));
plot(t3(3:end), e1_am2,   'DisplayName', sprintf('ARMAX-2 1-Step (RMSE %.3f V)', sqrt(mean(e1_am2.^2))));
yline(0, 'k-', 'HandleVisibility','off');
xlim([2 19.5]); xlabel('Waktu (s)'); ylabel('Residual e(k) (V)');
title('(a) Residual Error terhadap Waktu'); legend('Location','northeast');

subplot(1,2,2); hold on; grid on;
bar(lags, [acf_arx1' acf_am1' acf_am2']);
yline(conf95, 'k--', 'Batas 95%'); yline(-conf95, 'k--', 'HandleVisibility','off');
ylim([-0.45 0.45]); xlabel('Lag \tau (sampel)'); ylabel('Autokorelasi r_e(\tau)');
title('(b) Uji Whiteness ACF (Batas \pm 0.098)');
legend('ARX-1','ARMAX-1','ARMAX-2','Location','southeast');
exportgraphics(gcf, 'fig4c_2_residual_whiteness.png', 'Resolution', 300);

%% 6. GRAFIK Cros Val
figure('Color','w','Position',[140 140 620 320]); hold on; grid on;
plot(1:7, CV_FIT(:,1), 's--', 'LineWidth', 1.2, 'DisplayName', 'ARX-1');
plot(1:7, CV_FIT(:,3), 'v--', 'LineWidth', 1.2, 'DisplayName', 'OE-1');
plot(1:7, CV_FIT(:,5), '^-.', 'LineWidth', 1.2, 'DisplayName', 'ARMAX-1');
plot(1:7, CV_FIT(:,4), '*-',  'LineWidth', 1.5, 'DisplayName', 'OE-2');
plot(1:7, CV_FIT(:,6), 'o-',  'LineWidth', 1.5, 'DisplayName', 'ARMAX-2');
xline(3, 'k:', 'Data Latih (Uji 3)', 'LabelVerticalAlignment','bottom');
xticks(1:7); xticklabels({'Uji 1\n(14.7V)','Uji 2\n(11.9V)','Uji 3\n(10.3V)', ...
    'Uji 4\n(7.6V)','Uji 5\n(5.6V)','Uji 6\n(3.1V)','Uji 7\n(2.9V)'});
ylim([84 100]); xlabel('Dataset Validasi'); ylabel('Cross-Validation FIT (%)');
title('Uji Generalisasi (Model Dilatih pada Uji 3, Diuji ke Uji 1–7)');
legend('Location','southwest','NumColumns',2);
exportgraphics(gcf, 'fig4c_3_cross_validation.png', 'Resolution', 300);

disp('Selesai! 3 grafik tersimpan: fig4c_1, fig4c_2, fig4c_3.');

%% Read CSV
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