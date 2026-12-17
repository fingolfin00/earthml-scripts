; rmse_seasonal_time.ncl

begin
  fc_file = "/work/cmcc/cp1/CPS/CMCC-SPS_SKILL_SCORES/CMCC-SPS4/monthly/mslp/C3S/anom/mslp_sps4_05_ens_ano.1993-2022.nc"
  an_file = "/work/cmcc/cp1/CPS/VALIDATION/OBS/ERA5/monthly/mslp/anom/mslp_05_ano.1993-2022.nc"

  var_fc = "psl"
  var_an = "var151"

  f_fc = addfile(fc_file, "r")
  f_an = addfile(an_file, "r")

  fc = f_fc->$var_fc$      ; [year,time,lat,lon]
  an = f_an->$var_an$      ; [year,time,lat,lon]

  an = an / 100.0
  an@units = "hPa"

  printVarSummary(fc)
  printVarSummary(an)

  printMinMax(fc, True)
  printMinMax(an, True)

  print("sample fc = " + fc(0,0,90,180))
  print("sample an = " + an(0,0,90,180))

  ; ---- seasonal aggregation over monthly leadtimes ----
  ; windows:
  ; 0-1-2, 1-2-3, 2-3-4, 3-4-5

  dims = dimsizes(fc)
  nyear = dims(0)
  nlat  = dims(2)
  nlon  = dims(3)

  fc_seas = new((/4, nyear, nlat, nlon/), typeof(fc), fc@_FillValue)
  an_seas = new((/4, nyear, nlat, nlon/), typeof(an), fc@_FillValue)

  fc_seas(0,:,:,:) = dim_avg_n_Wrap(fc(:,0:2,:,:), 1)
  fc_seas(1,:,:,:) = dim_avg_n_Wrap(fc(:,1:3,:,:), 1)
  fc_seas(2,:,:,:) = dim_avg_n_Wrap(fc(:,2:4,:,:), 1)
  fc_seas(3,:,:,:) = dim_avg_n_Wrap(fc(:,3:5,:,:), 1)

  an_seas(0,:,:,:) = dim_avg_n_Wrap(an(:,0:2,:,:), 1)
  an_seas(1,:,:,:) = dim_avg_n_Wrap(an(:,1:3,:,:), 1)
  an_seas(2,:,:,:) = dim_avg_n_Wrap(an(:,2:4,:,:), 1)
  an_seas(3,:,:,:) = dim_avg_n_Wrap(an(:,3:5,:,:), 1)

  fc_seas!0 = "season"
  fc_seas!1 = "year"
  fc_seas!2 = "lat"
  fc_seas!3 = "lon"

  an_seas!0 = "season"
  an_seas!1 = "year"
  an_seas!2 = "lat"
  an_seas!3 = "lon"

  fc_seas&season = (/1.0, 2.0, 3.0, 4.0/)
  an_seas&season = (/1.0, 2.0, 3.0, 4.0/)

  fc_seas&lat = fc&lat
  fc_seas&lon = fc&lon
  an_seas&lat = an&lat
  an_seas&lon = an&lon

  printVarSummary(fc_seas)
  printVarSummary(an_seas)

  ; ---- RMSE over year dimension ----
  ; fc_seas dims are [season,year,lat,lon]
  ; year dimension is index 1

  rmse = dim_rmsd_n(fc_seas, an_seas, 1)

  rmse@long_name = "Seasonal RMSE over years"
  rmse@units = fc@units

  printVarSummary(rmse)
  printMinMax(rmse, True)

  ;---------------------------------------
  ; Name dimensions
  ;---------------------------------------

  rmse!0 = "leadtime"
  rmse!1 = "latitude"
  rmse!2 = "longitude"

  ; numeric leadtime (window centers)
  rmse&leadtime = (/1., 2., 3., 4./)

  ; lat/lon coordinates
  rmse&latitude  = fc&lat
  rmse&longitude = fc&lon

  ; seasonal labels
  leadtime_seasonal = (/"0-1-2","1-2-3","2-3-4","3-4-5"/)
  leadtime_seasonal!0 = "leadtime"
  leadtime_seasonal&leadtime = rmse&leadtime

  rmse@long_name = "Seasonal RMSE over years"
  rmse@units = "hPa"

  printVarSummary(rmse)

  system("rm -f rmse_seasonal_time.nc")
  fout = addfile("rmse_seasonal_time.nc","c")
  fout->rmse = rmse
end
