clc
close all
clear
            % Xc,   Yc,   a     b    theta  kappa_in  beta_in
min_ranges = [0,    0,   0.1,  0.1,   0,    0.5,     0.5];
max_ranges = [0.7,  0.7, 0.2,  0.2,   pi,    2,      0.9];
M = 350;
S = lhsdesign_modified(M,min_ranges,max_ranges);
writematrix(S,"A.txt");



function X_scaled=lhsdesign_modified(n,min_ranges_p,max_ranges_p)
%Inputs: 
%       n: number of radomly generated data points
%       min_ranges_p: [1xp] or [px1] vector that contains p values that correspond to the minimum value of each variable
%       max_ranges_p: [1xp] or [px1] vector that contains p values that correspond to the maximum value of each variable
%Outputs
%       X_scaled: [nxp] matrix of randomly generated variables within the
%       min/max range that the user specified
%            
p=length(min_ranges_p);
[M,N]=size(min_ranges_p);
if M<N
    min_ranges_p=min_ranges_p';
end
    
[M,N]=size(max_ranges_p);
if M<N
    max_ranges_p=max_ranges_p';
end
slope=max_ranges_p-min_ranges_p;
offset=min_ranges_p;
SLOPE=ones(n,p);
OFFSET=ones(n,p);
for i=1:p
    SLOPE(:,i)=ones(n,1).*slope(i);
    OFFSET(:,i)=ones(n,1).*offset(i);
end
X_normalized = lhsdesign(n,p);
X_scaled=SLOPE.*X_normalized+OFFSET;
end