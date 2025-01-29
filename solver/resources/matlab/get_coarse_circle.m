function get_coarse_circle(n_layers,radius,n_points_per_layer, file_name)
theta = 2*pi / n_points_per_layer;
n_total_points = n_layers * n_points_per_layer;

fileID = fopen(append(file_name, ".node"),'w');

fprintf(fileID, "%d 2 0 0\n", n_total_points+1);
index = 0;
for i = 1 : n_layers
    for j = 1 : n_points_per_layer
        x = radius(i) * cos((j-1) * theta);
        y = radius(i) * sin((j-1) * theta);
        fprintf(fileID, "%d %12.16f %12.16f\n", index, x, y);
        index = index + 1;
    end
end
fprintf(fileID, "%d 0 0\n", index);
fclose(fileID);

end